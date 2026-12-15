#!/usr/bin/env python3
"""Render recorded 21-keypoint Parquet data as an MP4 or PNG.

The renderer uses a rotating or static perspective camera, per-finger colors,
depth shading, a ground grid, and optional left/right tactile panels.  It only
depends on NumPy, PySide6, and Polars; no camera hardware is required.

New recordings include ``session.json`` beside the Parquet file.  View,
sample-rate, hand-side, and bimanual layout metadata are restored when present;
older recordings are inferred from their first valid frame.

Example::

    ./glove.sh replay data/session/chunk-000.parquet
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from dataclasses import dataclass
import os
from pathlib import Path
import re
import sys

import numpy as np
from scipy.spatial.transform import Rotation as R

def _sdk_root(start):
    for parent in [start, *start.parents]:
        if (parent / "algorithm").is_dir():
            return parent
    raise RuntimeError("cannot locate SDK root")

if getattr(sys, "frozen", False):
    PROJECT_ROOT = Path(sys._MEIPASS)
else:
    PROJECT_ROOT = _sdk_root(Path(__file__).resolve().parent)
ROOT = PROJECT_ROOT
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from glove_io.parquet_reader import (
    PARQUET_ERRORS, ReplayFile, array_column as _array_column, frame_array as _frame_array,
)
from gui import qt_raster as cv2  # noqa: E402
from gui.rendering.video_writer import VideoWriterError, open_mp4_writer  # noqa: E402
from gui.live_3d import (  # noqa: E402
    align_left_to_right_reference,
    apply_hand_display_rotation,
    hand_display_basis,
    place_hands_at_wrist_anchors,
)
from gui.live_3d_bimanual import (  # noqa: E402
    fixed_bimanual_display_rotations,
    remap_hand_root_motion,
    stabilize_bimanual_palm_bases,
)
from glove_io.session import recording_part_groups  # noqa: E402
from gui.rendering.tactile_overlay import (  # noqa: E402
    draw_bimanual_tactile_overlay, tactile_card_rects,
)
from glove_io.session import SESSION_FILENAME, load_session_metadata  # noqa: E402

N_HANDS, N_KPTS = 2, 21
W, H = 1280, 720
FOV_DEG = 50.0                                   # vertical field of view
_COL = "observation.keypoints.hand_3d"
_SM = "observation.keypoints.hand_3d_smoothed"
_TACTILE_COLUMNS = {
    "left": "observation.tactile.left_glove",
    "right": "observation.tactile.right_glove",
}
_IMU_COLUMNS = {
    "left": "observation.imu.left.quaternion",
    "right": "observation.imu.right.quaternion",
}
_RAW_TACTILE_COLUMNS = {
    side: f"observation.tactile.{side}_glove_raw" for side in ("left", "right")
}

# MANO 21-keypoint bone connections + groups: 0 thumb 1 index 2 middle 3 ring 4 pinky 5 metacarpal
BONES = [
    (0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 4, 0),                # thumb
    (0, 5, 1), (5, 6, 1), (6, 7, 1), (7, 8, 1),                # index
    (0, 9, 2), (9, 10, 2), (10, 11, 2), (11, 12, 2),           # middle
    (0, 13, 3), (13, 14, 3), (14, 15, 3), (15, 16, 3),         # ring
    (0, 17, 4), (17, 18, 4), (18, 19, 4), (19, 20, 4),         # pinky
    (5, 9, 5), (9, 13, 5), (13, 17, 5),                        # metacarpal
]
# Per-finger group colors (BGR)
FINGER_BGR = [
    (60, 80, 255),     # 0 thumb   red
    (60, 255, 255),    # 1 index   yellow
    (60, 220, 60),     # 2 middle  green
    (255, 210, 60),    # 3 ring    cyan
    (255, 120, 255),   # 4 pinky   purple
    (210, 210, 210),   # 5 metacarpal white
]
FINGER_NAMES = ["thumb", "index", "middle", "ring", "pinky"]


def _frame_order(columns):
    """Stable frame order, with null indices first as in Polars sort."""
    if "frame_index" not in columns:
        return None
    ids = np.asarray(columns["frame_index"])
    if ids.dtype.kind == "O":
        # Do not cast nullable 64-bit sequence numbers through float.
        positions = sorted(range(len(ids)), key=lambda i: (ids[i] is not None, ids[i]))
        return np.asarray(positions, dtype=np.int64)
    if np.all(ids[:-1] <= ids[1:]):
        return None
    return np.argsort(ids, kind="stable")


def load(path, smooth) -> tuple[np.ndarray, list[str], list[str]]:
    return _load_keypoints(_read_recording_table(Path(path), smooth=smooth, tactile=False), smooth)


def _load_keypoints(df: dict, smooth: bool):
    col = _SM if _SM in df and (smooth or _COL not in df) else _COL
    arr = _array_column(df[col], (N_HANDS, N_KPTS, 3))
    order = _frame_order(df)
    if order is not None:
        arr = arr[order]
    def lab(c):
        values = list(df[c]) if c in df else [""] * arr.shape[0]
        return [values[index] for index in order] if order is not None else values
    return arr, lab("observation.keypoints.hand_0_label"), \
        lab("observation.keypoints.hand_1_label")


def load_tactile(path) -> dict[str, np.ndarray | None]:
    """Load processed 16x16 tactile frames in recording frame order."""
    return _load_tactile(_read_recording_table(Path(path), smooth=None))


def _load_tactile(df: dict) -> dict[str, np.ndarray | None]:
    order = _frame_order(df)
    result: dict[str, np.ndarray | None] = {}
    for side, column in _TACTILE_COLUMNS.items():
        if column not in df:
            result[side] = None
            continue
        values = _array_column(df[column], (16, 16))
        result[side] = values[order] if order is not None else values
    return result


def _valid_palms(poses: np.ndarray) -> np.ndarray:
    """Reject missing or collapsed palm axes before using a frame for alignment."""
    forward = poses[..., [5, 9, 13, 17], :].mean(axis=-2) - poses[..., 0, :]
    across = poses[..., 5, :] - poses[..., 17, :]
    length = np.linalg.norm(forward, axis=-1)
    width_times_length = np.linalg.norm(np.cross(forward, across), axis=-1)
    return (np.isfinite(poses).all(axis=(-2, -1)) & (length > 1e-9)
            & (width_times_length > length * 1e-9))


def prepare_bimanual_replay(
        frames: np.ndarray,
        metadata: dict,
        separation_m: float = 0.30) -> tuple[np.ndarray, np.ndarray | None]:
    """Apply the live bimanual display transform without touching source data."""
    source = np.asarray(frames, dtype=np.float32).reshape(-1, 2, 21, 3)
    metadata = metadata if isinstance(metadata, dict) else {}
    initial = np.full((2, 21, 3), np.nan, np.float32)
    valid = _valid_palms(source)
    for slot in range(2):
        complete = source[valid[:, slot], slot]
        if len(complete):
            initial[slot] = complete[0]
    place, targets = _bimanual_replay_layout(initial, metadata, separation_m)
    if place is None:
        return source.copy(), targets
    return np.asarray([place(frame) for frame in source], dtype=np.float32), targets


def _bimanual_replay_layout(initial, metadata, separation_m):
    display = metadata.get("display")
    display = display if isinstance(display, dict) else {}

    saved_targets = display.get("palm_target_bases")
    if saved_targets is None:
        if not np.isfinite(initial).all():
            return None, None
        initial = initial.copy()
        initial[0] = apply_hand_display_rotation(
            initial[0], align_left_to_right_reference(initial[0], initial[1]))
        targets = np.stack([
            hand_display_basis(initial[slot]) for slot in range(2)])
    else:
        targets = np.asarray(saved_targets, dtype=float).reshape(2, 3, 3)

    fixed_matrices = display.get("fixed_rotation_matrices")
    use_dynamic_stabilization = bool(
        display.get("stabilize_palm_bases", fixed_matrices is None))
    if fixed_matrices is not None:
        fixed_rotations = [
            R.from_matrix(matrix)
            for matrix in np.asarray(fixed_matrices, dtype=float).reshape(2, 3, 3)
        ]
    elif not use_dynamic_stabilization:
        fixed_rotations = fixed_bimanual_display_rotations(initial, targets)
    else:
        fixed_rotations = None
    anchor_axis = -targets[1, :, 0]
    left_root_rotvec_sign = np.asarray(
        display.get("left_root_rotvec_sign", [1.0, 1.0, 1.0]),
        dtype=float).reshape(3)
    right_root_rotvec_sign = np.asarray(
        display.get("right_root_rotvec_sign", [1.0, 1.0, 1.0]),
        dtype=float).reshape(3)

    corrections = display.get("startup_corrections")
    if corrections is not None:
        corrections = R.from_matrix(np.asarray(corrections, dtype=float).reshape(2, 3, 3))

    def place(frame):
        valid = _valid_palms(frame)
        if fixed_rotations is None:
            # Dynamic palm stabilization is a both-hands operation; a frame
            # with a NaN slot (single-hand) is left in its raw pose.
            if valid.all():
                stable = stabilize_bimanual_palm_bases(frame, targets)
                frame_anchor_axis = None
            else:
                return frame.copy()
        else:
            stable = frame.copy()
            for slot, rotation in enumerate(fixed_rotations):
                if rotation is not None and valid[slot]:
                    stable[slot] = apply_hand_display_rotation(
                        stable[slot], rotation)
            # Both hands get the per-frame root-rotation remap, matching the
            # live viewer.  The remap is a handedness/sign correction for the
            # root rotation (it never changes how far each palm axis deviates
            # from its target basis); root drift removal is the stabilization
            # path above.  The per-slot isfinite guard keeps a connected single
            # hand transformed even when the other slot is NaN.
            for slot, signs in enumerate(
                    (left_root_rotvec_sign, right_root_rotvec_sign)):
                if valid[slot]:
                    stable[slot] = remap_hand_root_motion(
                        stable[slot], targets[slot], signs)
            frame_anchor_axis = anchor_axis
        placed = place_hands_at_wrist_anchors(
            stable, separation_m=separation_m,
            anchor_axis=frame_anchor_axis)
        if corrections is not None:
            for slot in range(2):
                if valid[slot]:
                    wrist = placed[slot, 0].copy()
                    placed[slot] = corrections[slot].apply(placed[slot] - wrist) + wrist
        return placed

    return place, targets


def _replay_grid_basis(targets):
    if targets is None:
        return None
    grid_x = -targets[1, :, 0]
    grid_y = targets[1, :, 1]
    grid_z = np.cross(grid_x, grid_y)
    grid_z /= max(float(np.linalg.norm(grid_z)), 1e-9)
    return np.stack([grid_x, grid_y, grid_z], axis=1)


class Camera:
    """Spherical-coordinate camera looking at the origin with perspective projection.
    pan_px is the image offset applied for drag panning.

    Three-axis rotation: yaw about the world vertical axis, elev about the
    horizontal axis, roll about the view (fwd) axis.  Keeps the same math as the
    Camera in pc/glove_21_live_3d.py so offline replay matches the live 3D view
    pixel-for-pixel.
    """

    def __init__(self, yaw_deg, elev_deg, dist, roll_deg=0.0, pan_px=(0.0, 0.0)):
        yaw, elev = np.deg2rad(yaw_deg), np.deg2rad(elev_deg)
        roll = np.deg2rad(roll_deg)
        cp = np.array([dist * np.cos(elev) * np.sin(yaw),
                       dist * np.sin(elev),
                       dist * np.cos(elev) * np.cos(yaw)])
        self.pos = cp
        self.fwd = -cp / np.linalg.norm(cp)
        self.right = np.cross(self.fwd, [0, 1, 0])
        self.right /= np.linalg.norm(self.right)
        self.up = np.cross(self.right, self.fwd)
        # Roll about the view axis: rotate the image-plane basis by the roll angle
        cos_r, sin_r = np.cos(roll), np.sin(roll)
        r0, u0 = self.right, self.up
        self.right = r0 * cos_r + u0 * sin_r
        self.up = -r0 * sin_r + u0 * cos_r
        self.f = (H / 2) / np.tan(np.deg2rad(FOV_DEG) / 2)
        self.pan_px = [float(pan_px[0]), float(pan_px[1])]

    def project(self, pts3d):
        """(N,3) → (N,2) image coordinates + (N,) depth (positive in front of the camera)."""
        v = pts3d - self.pos
        z = v @ self.fwd
        x = v @ self.right
        y = v @ self.up
        u = self.f * x / z + W / 2
        vv = H / 2 - self.f * y / z
        u += self.pan_px[0]
        vv += self.pan_px[1]
        return np.stack([u, vv], -1), z


def _fit_dist(kpts) -> float:
    """Set the camera distance from the spatial scale of the whole dataset so the hand stays in frame."""
    v = kpts[np.isfinite(kpts).all(axis=-1)]
    if len(v) == 0:
        return 0.5
    r = float(np.abs(v).max())
    return max(0.25, r * 2.6 + 0.1)


def _bg() -> np.ndarray:
    img = np.full((H, W, 3), 12, np.uint8)
    # Light gradient at the top adds depth.
    for y in range(H):
        img[y] = np.full(3, 10 + int(10 * y / H), np.uint8)
    return img


def _grid(img, cam, r: float, basis: np.ndarray | None = None) -> None:
    """Draw a grid in world z=0 or a supplied [x, y, normal] basis."""
    grid_basis = (np.eye(3, dtype=float) if basis is None
                  else np.asarray(basis, dtype=float).reshape(3, 3))
    axis_x, axis_y, axis_z = (
        grid_basis[:, 0], grid_basis[:, 1], grid_basis[:, 2])
    x = [(i / 6) * r for i in range(-6, 7)]
    lines = ([(axis_x * v - axis_y * r,
               axis_x * v + axis_y * r) for v in x]
             + [(-axis_x * r + axis_y * v,
                 axis_x * r + axis_y * v) for v in x])
    for p0, p1 in lines:
        pts, z = cam.project(np.array([p0, p1], np.float32))
        if (z > 0).all():
            cv2.line(img, tuple(pts[0].astype(int)), tuple(pts[1].astype(int)),
                     (40, 44, 52), 1, cv2.LINE_AA)
    # Axes (BGR): X red Y green Z blue
    origin = np.zeros((3,), np.float32)
    for axis, col in [(axis_x * r, (40, 60, 255)),
                      (axis_y * r, (40, 255, 60)),
                      (axis_z * r, (255, 60, 40))]:
        pts, z = cam.project(np.stack([origin, axis]))
        if (z > 0).all():
            cv2.line(img, tuple(pts[0].astype(int)), tuple(pts[1].astype(int)),
                     col, 2, cv2.LINE_AA)


def _draw_hand(img, cam, kpts, hand_idx) -> None:
    pts, z = cam.project(kpts)                       # (21,2) + (21,)
    vis = np.isfinite(kpts).all(axis=1) & (z > 0)
    # Depth shading (near bright, far dim); fingers slightly brighter than metacarpals
    zmin, zmax = 0.05, 0.6
    lum = np.clip((zmax - z) / (zmax - zmin), 0.35, 1.0)
    for a, b, g in BONES:
        if vis[a] and vis[b]:
            k = 0.5 * (lum[a] + lum[b])
            col = tuple(int(c * k) for c in FINGER_BGR[g])
            cv2.line(img, tuple(pts[a].astype(int)), tuple(pts[b].astype(int)),
                     col, 3, cv2.LINE_AA)
    for p, ok, g in zip(pts, vis, range(21)):
        if ok:
            # White dot radius 2, matching the pc/glove_21_live_3d.py live preview (pixel-aligned)
            cv2.circle(img, tuple(p.astype(int)), 2, (255, 255, 255), -1, cv2.LINE_AA)


def render_frame(
        kpts, lab0, lab1, i, n, cam, title, grid_r=None,
        grid_basis: np.ndarray | None = None,
        tactile_frames: dict[str, np.ndarray | None] | None = None,
        tactile_threshold: float = 0.0,
        tactile_scale: float = 0.6) -> np.ndarray:
    img = _bg()
    if grid_r is None:
        grid_r = _fit_dist(kpts) * 0.5  # grid/axes scaled to half the hand span
    _grid(img, cam, grid_r, basis=grid_basis)
    for s in range(N_HANDS):
        _draw_hand(img, cam, kpts[s], s)
    cv2.putText(img, title, (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (240, 240, 240), 2, cv2.LINE_AA)
    cv2.putText(img, f"frame {i}/{n - 1}", (W - 240, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 1, cv2.LINE_AA)
    for dy, lab in ((66, lab0), (92, lab1)):
        if lab:
            cv2.putText(img, lab, (20, dy), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (170, 170, 170), 1, cv2.LINE_AA)
    if tactile_frames is not None:
        draw_bimanual_tactile_overlay(
            img,
            tactile_frames,
            threshold=tactile_threshold,
            scale=tactile_scale,
        )
    return img


_NUMBERED_CHUNK = re.compile(r"chunk-(\d+)\.parquet", re.IGNORECASE)
_LABEL_COLUMNS = ("observation.keypoints.hand_0_label", "observation.keypoints.hand_1_label")
_PRESENT_COLUMNS = ("observation.keypoints.hand_0_present", "observation.keypoints.hand_1_present")
_PAGE_FRAMES = 240


def playback_metadata(source: Path) -> dict:
    """Read the sidecar for a session folder or one of its recordings."""
    source = Path(source)
    folder_selected = source.is_dir()
    try:
        metadata = load_session_metadata(source / SESSION_FILENAME if folder_selected else source)
    except (OSError, RuntimeError, UnicodeError):
        return {}
    if folder_selected or not metadata:
        return metadata
    declared = metadata.get("parquet_file")
    if isinstance(declared, str) and source.name == declared:
        return metadata
    declared_chunk = isinstance(declared, str) and _NUMBERED_CHUNK.fullmatch(declared)
    if _NUMBERED_CHUNK.fullmatch(source.name) and (declared is None or declared_chunk):
        return metadata
    # Older sidecars may omit the filename. A lone Parquet is unambiguous.
    if declared is None:
        try:
            siblings = (path for path in source.parent.iterdir()
                        if path.is_file() and path.suffix.lower() == ".parquet")
            if all(path == source for path in siblings):
                return metadata
        except OSError:
            pass
    return {}


def _staged_parts(path: Path) -> list[Path]:
    groups = recording_part_groups(path)
    # Multiple writers could share one target before session paths were claimed.
    return groups[0] if len(groups) == 1 else []


def _recording_sources(source: Path) -> tuple[list[Path], dict]:
    if source.suffix.lower() == ".parquet" and (source.is_file() or _staged_parts(source)):
        return [source], playback_metadata(source)
    if source.is_dir():
        folder = source
    elif source.is_file() and source.name == SESSION_FILENAME:
        folder = source.parent
    else:
        raise ValueError(f"Select a Parquet recording, {SESSION_FILENAME}, or session folder: {source}")

    metadata = playback_metadata(folder)
    declared = metadata.get("parquet_file")
    parquet = sorted(path for path in folder.iterdir()
                     if path.is_file() and path.suffix.lower() == ".parquet")
    if declared is not None:
        named = next((path for path in parquet if path.name == declared), None)
        if named is None:
            if isinstance(declared, str) and Path(declared).name == declared:
                unpublished = folder / declared
                if unpublished.suffix.lower() == ".parquet" and _staged_parts(unpublished):
                    return [unpublished], metadata
            raise ValueError(f"Session recording is missing: {declared}")
        if not _NUMBERED_CHUNK.fullmatch(named.name):
            return [named], metadata
    chunks = [(int(match[1]), path) for path in parquet
              if (match := _NUMBERED_CHUNK.fullmatch(path.name))]
    if chunks:
        return [path for _, path in sorted(chunks)], metadata
    if len(parquet) == 1:
        return parquet, metadata
    raise ValueError(f"Select a Parquet file in this folder: {folder}")


@dataclass
class _ReplayChunk:
    rows: ReplayFile
    columns: set[str]
    count: int
    timestamps: np.ndarray | None
    order: np.ndarray | None = None

    path: Path | None = None
    frame_bounds: tuple[int, int] | None = None
    published: tuple[Path, int] | None = None

    @classmethod
    def open(cls, path: Path, *, timeline=True):
        rows = ReplayFile(path)
        columns = rows.columns
        if _COL not in columns and _SM not in columns:
            raise ValueError(f"No recorded hand keypoints in {path.name}")
        fields = ["frame_index"] if "frame_index" in columns else []
        if timeline and "timestamp" in columns:
            fields.append("timestamp")
        index = rows.read(fields) if fields else {}
        order = _frame_order(index)
        rows.release_cache()
        timestamps = None
        if "timestamp" in index:
            timestamps = np.asarray(index["timestamp"], dtype=np.float64)
            if order is not None:
                timestamps = timestamps[order]
        bounds = None
        if rows.count and "frame_index" in index:
            ids = np.asarray(index["frame_index"])
            if ids.dtype.kind in "iu":
                if order is not None:
                    ids = ids[order]
                if np.all(np.diff(ids) == 1):
                    bounds = int(ids[0]), int(ids[-1])
        return cls(rows, columns, rows.count, timestamps, order, path, bounds)

    def page(self, fields, start, length=_PAGE_FRAMES):
        return self.rows.read(fields, start, min(length, self.count - start),
                              order=self.order, published=self.published)

    def keypoint_column(self, smooth: bool) -> str:
        return _SM if _COL not in self.columns or (smooth and _SM in self.columns) else _COL

    def first_pose(self, slot: int, smooth: bool) -> np.ndarray | None:
        column = self.keypoint_column(smooth)
        flag = _PRESENT_COLUMNS[slot]
        for start in range(0, self.count, _PAGE_FRAMES):
            present = None
            if flag in self.columns:
                present = np.asarray(self.page([flag], start)[flag], dtype=bool)
                if not present.any():
                    continue
            page = self.page([column], start)
            poses = _array_column(page[column], (N_HANDS, N_KPTS, 3))[:, slot]
            valid = _valid_palms(poses)
            if present is not None:
                valid &= present
            complete = np.flatnonzero(valid)
            if complete.size:
                return poses[complete[0]].copy()
        return None


def _open_recording_chunks(
    path: Path, parts: list[Path], metadata: dict, *, timeline=True,
) -> list[_ReplayChunk]:
    prefix = _ReplayChunk.open(path, timeline=timeline) if path.is_file() else None
    if not parts and prefix is None:
        # Preserve the normal read error when the selected recording disappears.
        return [_ReplayChunk.open(path, timeline=timeline)]
    chunks = [prefix] if prefix is not None and prefix.count else []
    if not parts:
        return chunks
    if chunks:
        if prefix.frame_bounds is None:
            return chunks
        recorded = metadata.get("recording")
        if (metadata.get("parquet_file") == path.name and isinstance(recorded, dict)
                and recorded.get("frame_count") == prefix.count):
            return chunks
        first_index, last_index = prefix.frame_bounds
    else:
        first_index, last_index = 0, -1
    for part in parts:
        try:
            batch = _ReplayChunk.open(part, timeline=timeline)
        except PARQUET_ERRORS:
            if not part.is_file() and path.is_file():
                published = _ReplayChunk.open(path, timeline=timeline)
                if published.count > (prefix.count if prefix is not None else 0):
                    return [published]
            break
        if batch.frame_bounds is None or (chunks and batch.columns != chunks[0].columns):
            break
        start, end = batch.frame_bounds
        if end <= last_index:
            # The merge may have reached the public file before cleanup ran.
            continue
        if start != last_index + 1:
            break
        batch.published = path, start - first_index
        chunks.append(batch)
        last_index = end
    return chunks


def _read_recording_table(path: Path, *, smooth=False, tactile=True) -> dict:
    """Project one pose source (None for tactile only) and optional pressure."""
    parts = _staged_parts(path)
    if parts:
        chunks = _open_recording_chunks(path, parts, playback_metadata(path), timeline=False)
        if not chunks:
            raise ValueError("Recording contains no keypoint frames")
        columns = chunks[0].columns
    else:
        rows = ReplayFile(path)
        columns = rows.columns
    fields = {"frame_index"}
    if smooth is not None:
        fields.update(_LABEL_COLUMNS)
        fields.add(_SM if _COL not in columns or (smooth and _SM in columns) else _COL)
    if tactile:
        fields.update(_TACTILE_COLUMNS.values())
    fields &= columns
    if not parts:
        return rows.read(fields)
    pages = [chunk.page(fields, 0, chunk.count) for chunk in chunks]
    if len(pages) == 1:
        return pages[0]
    result = {}
    for field in fields:
        arrays = [page[field] for page in pages]
        if all(isinstance(a, np.ndarray) and a.shape[1:] == arrays[0].shape[1:]
               for a in arrays):
            result[field] = np.concatenate(arrays)
        else:
            result[field] = [row for array in arrays for row in array]
    return result


@dataclass(frozen=True)
class ReplayViewportFrame:
    """One untransformed recorded frame, with left/right in slots 0/1.

    Logical IMU quaternions are XYZW in sensor order.  They are supplied as
    recorded, not as reconstructed meshes; calibration provenance and solver
    settings must be checked before using them to reproduce a MANO surface.
    """
    index: int
    timestamp_s: float
    joints_m: np.ndarray
    smoothed_joints_m: np.ndarray | None
    present: tuple[bool, bool]
    valid: tuple[bool, bool]
    labels: tuple[str, str]
    pressure: dict[str, np.ndarray | None]
    pressure_raw: dict[str, np.ndarray | None]
    imu_xyzw: dict[str, np.ndarray | None]
    mesh_vertices_m: dict[str, np.ndarray | None]
    stage2: tuple[bool, bool] | None
    propagated: tuple[bool, bool] | None


def _timeline(chunks: list[_ReplayChunk], fps: float) -> np.ndarray:
    parts = []
    last_raw = None
    for chunk in chunks:
        stamps = chunk.timestamps
        valid = (stamps is not None and np.isfinite(stamps).all()
                 and (len(stamps) == 1
                      or (stamps[-1] > stamps[0] and (np.diff(stamps) >= 0).all())))
        start = parts[-1][-1] + 1.0 / fps if parts else 0.0
        if valid:
            if last_raw is not None and stamps[0] > last_raw:
                start = parts[-1][-1] + float(stamps[0] - last_raw)
            parts.append(stamps - stamps[0] + start)
            last_raw = stamps[-1]
        else:
            parts.append(start + np.arange(chunk.count, dtype=float) / fps)
            last_raw = None
    return np.concatenate(parts)


class ReplayRecording:
    """Seekable recording over Parquet, sharing the MP4 renderer and pose layout."""

    def __init__(self, source: Path | str):
        self.source = Path(source).expanduser().resolve()
        sources, metadata = _recording_sources(self.source)
        self.metadata = metadata
        self._chunks = [chunk for path in sources
                        for chunk in _open_recording_chunks(path, _staged_parts(path), metadata)
                        if chunk.count]
        if not self._chunks:
            raise ValueError("Recording contains no keypoint frames")
        self._starts = [0, *np.cumsum([chunk.count for chunk in self._chunks], dtype=int)]
        try:
            fps = float(metadata.get("sample_fps", 30.0))
        except (TypeError, ValueError):
            fps = 30.0
        self.timestamps = _timeline(self._chunks, fps if np.isfinite(fps) and fps > 0 else 30.0)
        self.duration_s = float(self.timestamps[-1])
        display = metadata.get("display")
        display = display if isinstance(display, dict) else {}
        self._smooth = display.get("recorded_source") in ("smooth", "smoothed")
        initial = np.full((N_HANDS, N_KPTS, 3), np.nan, np.float32)
        for slot, side in enumerate(("left", "right")):
            sides = metadata.get("sides")
            if isinstance(sides, list) and sides and side not in sides:
                continue
            for chunk in self._chunks:
                pose = chunk.first_pose(slot, self._smooth)
                chunk.rows.release_cache()
                if pose is not None:
                    initial[slot] = pose
                    break
        self._place = None
        targets = None
        if display or np.isfinite(initial).all():
            self._place, targets = _bimanual_replay_layout(
                initial, metadata, float(display.get("separation_m", 0.30)))
        fitted = self._place(initial) if self._place is not None else initial
        self._grid_basis = _replay_grid_basis(targets)
        view = metadata.get("view")
        view = view if isinstance(view, dict) else {}
        dist = float(view["dist"]) if view.get("dist") is not None else _fit_dist(fitted)
        self.initial_view = {"yaw": float(view.get("yaw", 180.0)),
                             "elev": float(view.get("elev", 25.0)), "dist": dist,
                             "roll": float(view.get("roll", 0.0)),
                             "pan_px": list(view.get("pan_px", (0.0, 0.0)))}
        self._camera = Camera(self.initial_view["yaw"], self.initial_view["elev"], dist,
                              roll_deg=self.initial_view["roll"], pan_px=self.initial_view["pan_px"])
        self._grid_r = max(0.1, dist * 0.5)
        self._active_chunk = None
        self._page_id = None
        self._page = None
        self._viewport_page_id = None
        self._viewport_page = None
        self._recorded_meshes = None

    def _activate_chunk(self, chunk_id):
        chunk = self._chunks[chunk_id]
        if self._active_chunk is not chunk:
            if self._active_chunk is not None:
                self._active_chunk.rows.release_cache()
            self._page_id = self._page = None
            self._viewport_page_id = self._viewport_page = None
            self._active_chunk = chunk
        return chunk

    @property
    def frame_count(self) -> int:
        return len(self.timestamps)

    def frame_at(self, elapsed_s: float) -> int:
        if elapsed_s <= 0.0:
            return 0
        return max(0, int(self.timestamps.searchsorted(elapsed_s, side="right")) - 1)

    def viewport_frame(self, index: int) -> ReplayViewportFrame:
        """Read raw joints and reconstruct verified meshes on the caller's thread.

        Intended to run on the playback worker. Missing IMUs/calibration or a
        failed consistency check yield no mesh; the recorded joints remain the
        authoritative fallback.
        """
        return self._read_viewport_frame(index, display=False)

    def display_frame(self, index: int) -> ReplayViewportFrame:
        """Select the recording's display source and verify meshes against it.

        Run on the playback worker. ``viewport_frame`` remains available for
        callers that require the original raw joint data.
        """
        return self._read_viewport_frame(index, display=True)

    def _read_viewport_frame(self, index: int, *, display: bool) -> ReplayViewportFrame:
        if not 0 <= index < self.frame_count:
            raise IndexError(index)
        chunk_id = bisect_right(self._starts, index) - 1
        chunk = self._activate_chunk(chunk_id)
        row = index - self._starts[chunk_id]
        page_start = (row // _PAGE_FRAMES) * _PAGE_FRAMES
        if self._viewport_page_id != (chunk_id, page_start):
            column = chunk.keypoint_column(False)
            requested = {column, _SM, *_LABEL_COLUMNS, *_PRESENT_COLUMNS,
                         "observation.keypoints.stage2", "observation.keypoints.propagated",
                         *_TACTILE_COLUMNS.values(), *_RAW_TACTILE_COLUMNS.values(),
                         *_IMU_COLUMNS.values(), "observation.imu.quaternion"}
            fields = [name for name in requested if name in chunk.columns]
            data = chunk.page(fields, page_start)
            self._viewport_page = (column, data)
            self._viewport_page_id = chunk_id, page_start
        column, data = self._viewport_page
        item = int(row - page_start)

        def vector(name, shape, *, allow_nonfinite=False):
            if name not in data:
                return None
            value = data[name][item]
            if value is None:
                return None
            value = _frame_array(value, shape)
            if value is None:
                return None
            return value if allow_nonfinite or np.isfinite(value).any() else None

        joints = vector(column, (2, 21, 3))
        if joints is None:
            joints = np.full((2, 21, 3), np.nan, np.float32)
        smooth = vector(_SM, (2, 21, 3), allow_nonfinite=True)
        if display and self._smooth and _SM in data:
            joints = smooth if smooth is not None else np.full((2, 21, 3), np.nan, np.float32)
        inferred = _valid_palms(joints)
        present = tuple(bool(data[name][item]) if name in data
                        else bool(inferred[slot])
                        for slot, name in enumerate(_PRESENT_COLUMNS))
        valid = tuple(bool(present[slot] and inferred[slot]) for slot in range(2))
        labels = tuple(str(data[name][item] or "") if name in data else ""
                       for name in _LABEL_COLUMNS)
        pressure = {side: vector(name, (16, 16)) for side, name in _TACTILE_COLUMNS.items()}
        pressure_raw = {side: vector(name, (16, 16)) for side, name in _RAW_TACTILE_COLUMNS.items()}
        imu = {}
        for side, name in _IMU_COLUMNS.items():
            if side == "right" and name not in data:
                name = "observation.imu.quaternion"
            imu[side] = vector(name, (16, 4))

        def flags(name):
            if name not in data or data[name][item] is None:
                return None
            values = data[name][item]
            if np.shape(values) == (2,) and np.asarray(values).dtype.kind == 'b':
                return tuple(bool(value) for value in values)
            return None

        meshes = {"left": None, "right": None}
        if any(valid[slot] and imu[side] is not None
               for slot, side in enumerate(("left", "right"))):
            if self._recorded_meshes is None:
                from gui.rendering.replay_mesh import RecordedMeshes
                self._recorded_meshes = RecordedMeshes(self.source, self.metadata)
            for slot, side in enumerate(("left", "right")):
                if valid[slot] and imu[side] is not None:
                    meshes[side] = self._recorded_meshes.for_hand(side, imu[side], joints[slot])
        return ReplayViewportFrame(index, float(self.timestamps[index]), joints, smooth,
                                   present, valid, labels, pressure, pressure_raw, imu, meshes,
                                   flags("observation.keypoints.stage2"),
                                   flags("observation.keypoints.propagated"))

    def render(self, index: int) -> np.ndarray:
        return self.render_player_frame(index, False)[0]

    def render_player_frame(self, index: int, pressure: bool):
        if not 0 <= index < self.frame_count:
            raise IndexError(index)
        chunk_id = bisect_right(self._starts, index) - 1
        chunk = self._activate_chunk(chunk_id)
        row = index - self._starts[chunk_id]
        page_start = (row // _PAGE_FRAMES) * _PAGE_FRAMES
        if self._page_id != (chunk_id, page_start, pressure):
            column = chunk.keypoint_column(self._smooth)
            optional = (*_LABEL_COLUMNS, *_TACTILE_COLUMNS.values()) if pressure else _LABEL_COLUMNS
            data = chunk.page([column, *(name for name in optional if name in chunk.columns)], page_start)
            self._page = (
                _array_column(data[column], (N_HANDS, N_KPTS, 3)),
                [list(data[name]) if name in data else [""] * len(data[column])
                 for name in _LABEL_COLUMNS],
                {side: _array_column(data[name], (16, 16)) if name in data else None
                 for side, name in _TACTILE_COLUMNS.items()},
            )
            self._page_id = chunk_id, page_start, pressure
        kpts, labels, tactile = self._page
        item = row - page_start
        frame = kpts[item]
        collapsed = np.isfinite(frame).all(axis=(1, 2)) & ~_valid_palms(frame)
        if collapsed.any():
            frame = frame.copy()
            frame[collapsed] = np.nan
        if self._place is not None:
            frame = self._place(frame)
        image = render_frame(
            frame, labels[0][item], labels[1][item], index, self.frame_count,
            self._camera, "", self._grid_r, self._grid_basis,
        )
        return image, {side: values[item] if values is not None else None
                       for side, values in tactile.items()} if pressure else None


def render_player_pressure(tactile_frames: dict | None) -> np.ndarray | None:
    """Draw the existing pressure cards on their own surface beside the hands."""
    cards = []
    scale = 0.30
    if tactile_frames is not None:
        for side, frame in tactile_frames.items():
            canvas = np.full((380, 540, 3), (24, 16, 12), dtype=np.uint8)
            frames = {side: frame}
            rect = tactile_card_rects(canvas.shape, frames, scale=scale).get(side)
            if rect is None:
                continue
            draw_bimanual_tactile_overlay(canvas, frames, scale=scale)
            x0, y0, x1, y1 = rect
            cards.append(canvas[y0:y1, x0:x1])
    if not cards:
        return None
    if len(cards) == 1:
        return cards[0].copy()
    gap = np.full((8, cards[0].shape[1], 3), (24, 16, 12), dtype=np.uint8)
    return np.concatenate((cards[0], gap, cards[1]))


def main(argv=None, required_hands: tuple[str, ...] = (),
         layout_separation: float = 0.0, *, report=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 exit_on_error=report is None)
    if report is None:
        report = print
    ap.add_argument("input", help="Input Parquet path")
    ap.add_argument("--view", default=None, choices=("rotating", "static"),
                    help="Default: static with session.json, otherwise rotating")
    ap.add_argument("--revolutions", type=float, default=2.0, help="Camera revolutions")
    ap.add_argument("--yaw", type=float, default=None,
                    help="Static-view yaw; default: session.json or 180")
    ap.add_argument("--elev", type=float, default=None,
                    help="Elevation; default: session.json or 25")
    ap.add_argument("--roll", type=float, default=None,
                    help="Camera roll in degrees")
    ap.add_argument("--dist", type=float, default=None,
                    help="Camera distance in metres; default: fit recording")
    ap.add_argument("--pan", default=None,
                    help="Image pan in pixels as x,y")
    ap.add_argument("--smooth", action="store_true", help="Use hand_3d_smoothed")
    ap.add_argument("--fps", type=float, default=None,
                    help="Default: session sample rate or 30")
    ap.add_argument("--out", help="Output MP4; default: preview.mp4 beside Parquet")
    ap.add_argument("--frame", type=int, default=None, help="Render only frame N as PNG")
    ap.add_argument("--no-tactile", action="store_true",
                    help="Disable recorded tactile overlays")
    ap.add_argument("--tactile-threshold", type=float, default=0.0,
                    help="Set tactile samples below this value to zero")
    ap.add_argument("--tactile-scale", type=float, default=0.6,
                    help="Tactile-panel scale; default matches bimanual live")
    try:
        args = ap.parse_args(argv)
    except argparse.ArgumentError as exc:
        raise SystemExit(str(exc)) from exc

    source = Path(args.input)
    if not source.is_file() and not _staged_parts(source):
        raise SystemExit(f"Error: file does not exist: {args.input}")

    metadata = playback_metadata(source)
    table = _read_recording_table(source, smooth=args.smooth, tactile=not args.no_tactile)
    kpts, lab0, lab1 = _load_keypoints(table, args.smooth)
    if not len(kpts):
        raise SystemExit("Error: recording contains no keypoint frames")
    tactile = ({"left": None, "right": None}
               if args.no_tactile else _load_tactile(table))
    del table
    present = {
        "left": bool(np.any(np.all(np.isfinite(kpts[:, 0]), axis=-1))),
        "right": bool(np.any(np.all(np.isfinite(kpts[:, 1]), axis=-1))),
    }
    missing_required = [side for side in required_hands if not present.get(side, False)]
    if missing_required:
        raise SystemExit(
            f"Error: required hand slots are missing: {missing_required}; present={present}")

    # The other slot is NaN for single-hand recordings; both slots valid means
    # the recording is unambiguously bimanual, so older bimanual recordings
    # without session.json still get the compatible palm-basis inference.
    is_bimanual = bool(present["left"] and present["right"])
    view_meta = metadata.get("view") if isinstance(metadata.get("view"), dict) else {}
    display_meta = (metadata.get("display")
                    if isinstance(metadata.get("display"), dict) else {})
    separation_m = float(
        display_meta.get("separation_m", layout_separation or 0.30))
    grid_basis = None
    # Apply the live bimanual display transform whenever the recording carries
    # display metadata (written by live_3d_bimanual_auto) -- including single-
    # hand takes, whose other slot is NaN but whose live view was still
    # rotated/anchored.  Older bimanual recordings without metadata keep the
    # both-hands inference via is_bimanual.
    if bool(display_meta) or is_bimanual:
        kpts, targets = prepare_bimanual_replay(
            kpts, metadata, separation_m=separation_m)
        if targets is not None:
            grid_basis = _replay_grid_basis(targets)
            if display_meta.get("palm_target_bases") is None:
                report("[Info] Inferred palm bases from the first complete pose for each hand")
            motion_mode = ("per-frame palm stabilization"
                           if display_meta.get("stabilize_palm_bases", True)
                           else "fixed startup alignment with root motion preserved")
            report(
                f"Bimanual layout: {separation_m * 100:.1f} cm wrist separation; "
                f"{motion_mode}")

    view_mode = args.view or ("static" if metadata else "rotating")
    yaw_value = float(args.yaw if args.yaw is not None
                      else view_meta.get("yaw", 180.0))
    elev_value = float(args.elev if args.elev is not None
                       else view_meta.get("elev", 25.0))
    roll_value = float(args.roll if args.roll is not None
                       else view_meta.get("roll", 0.0))
    fps_value = float(args.fps if args.fps is not None
                      else metadata.get("sample_fps", 30.0))
    n = kpts.shape[0]
    tactile_valid_frames = sum(
        int(np.isfinite(values).any(axis=(1, 2)).sum())
        for values in tactile.values() if values is not None)
    tactile_nonzero = sum(
        int(np.count_nonzero(np.nan_to_num(values)))
        for values in tactile.values() if values is not None)
    if not args.no_tactile and tactile_valid_frames:
        report(
            f"Tactile replay: {tactile_valid_frames} valid hand-frames, "
            f"{tactile_nonzero} non-zero samples")
    stem = os.path.splitext(os.path.basename(args.input))[0]
    title = f"{stem} ({'smoothed' if args.smooth else 'hand_3d'}, {view_mode})"
    pan_source = args.pan
    if pan_source is None:
        pan_values = view_meta.get("pan_px", [0.0, 0.0])
        pan_source = ",".join(str(value) for value in pan_values)
    try:
        pan = tuple(float(v) for v in pan_source.split(","))
        if len(pan) != 2:
            raise ValueError
    except ValueError:
        raise SystemExit(f"Error: --pan requires x,y; got {pan_source!r}")
    metadata_dist = view_meta.get("dist") if metadata else None
    dist = (args.dist if args.dist is not None
            else float(metadata_dist) if metadata_dist is not None
            else _fit_dist(kpts))
    fixed_dist = args.dist is not None or metadata_dist is not None
    grid_r = max(0.1, dist * 0.5) if fixed_dist else None
    report(f"Loaded {n} frames; camera distance {dist:.3f} m"
           + (" (fixed)" if fixed_dist else " (auto-fit)"))

    def cam_at(i):
        if view_mode == "static":
            yaw = yaw_value
        else:
            yaw = 360.0 * args.revolutions * i / max(n - 1, 1)
        return Camera(yaw, elev_value, dist, roll_deg=roll_value, pan_px=pan)

    def layout_at(frame, camera):
        del camera
        return frame

    def tactile_at(index: int) -> dict[str, np.ndarray | None]:
        return {
            side: (None if values is None else values[index])
            for side, values in tactile.items()
        }

    if args.frame is not None:
        if not 0 <= args.frame < n:
            raise SystemExit(f"Error: --frame must be in 0..{n - 1}")
        camera = cam_at(args.frame)
        img = render_frame(layout_at(kpts[args.frame], camera),
                           lab0[args.frame], lab1[args.frame],
                           args.frame, n, camera, title, grid_r, grid_basis,
                           tactile_at(args.frame), args.tactile_threshold,
                           args.tactile_scale)
        png = str(Path(args.input).resolve().parent / f"preview_frame{args.frame}.png")
        cv2.imwrite(png, img)
        report(f"Preview frame: {png}")
        return

    out = args.out or str(Path(args.input).resolve().parent / "preview.mp4")
    try:
        with open_mp4_writer(out, fps_value, (W, H)) as write_frame:
            for i in range(n):
                camera = cam_at(i)
                write_frame(render_frame(
                    layout_at(kpts[i], camera), lab0[i], lab1[i],
                    i, n, camera, title, grid_r, grid_basis,
                    tactile_at(i), args.tactile_threshold, args.tactile_scale))
    except VideoWriterError as exc:
        raise SystemExit(f"Error: cannot create MP4: {out} ({exc})") from exc
    report(f"Video: {out} ({n} frames at {fps_value:g} fps)")


if __name__ == "__main__":
    main()
