"""Recover a recorded hand surface only when it agrees with the saved joints."""

from pathlib import Path, PureWindowsPath
import sys

import numpy as np


class RecordedMeshes:
    """One lazy, offline pose processor per hand for a single recording."""

    def __init__(self, source, metadata):
        source = Path(source)
        self._folder = source if source.is_dir() else source.parent
        self._paths = metadata.get("calibration_files")
        self._processors = {}

    def _open(self, side):
        from sdk import open_pose_processor

        if not isinstance(self._paths, dict) or not isinstance(self._paths.get(side), str):
            return None
        path = Path(self._paths[side])
        if path.suffix.lower() != ".json":
            return None
        root = (Path(sys.executable).parent if getattr(sys, "frozen", False)
                else Path(__file__).resolve().parents[2])
        # Windows recordings may later be opened on another platform.
        name = PureWindowsPath(path).name
        for candidate in dict.fromkeys((self._folder / path, self._folder / name,
                                        root / "calibration" / name)):
            if candidate.is_file():
                return open_pose_processor(side, candidate)
        return None

    def for_hand(self, side, imu_xyzw, raw_joints_m):
        if imu_xyzw is None or raw_joints_m is None:
            return None
        joints = np.asarray(raw_joints_m)
        imu = np.asarray(imu_xyzw)
        if (joints.shape != (21, 3) or imu.shape != (16, 4)
                or not np.isfinite(joints).all() or not np.isfinite(imu).all()):
            return None
        if side not in self._processors:
            try:
                self._processors[side] = self._open(side)
            except (OSError, RuntimeError, ValueError, TypeError, KeyError, ImportError):
                # Recordings travel separately from their optional calibration.
                self._processors[side] = None
        processor = self._processors[side]
        if processor is None:
            return None
        try:
            solved = processor.solve(imu).joints_m
        except (ValueError, RuntimeError, FloatingPointError):
            return None
        offset = joints[0] - solved[0]
        errors = np.linalg.norm(solved + offset - joints, axis=1)
        # The recorded points are authoritative if the original solver settings
        # or calibration have changed since acquisition.
        if not np.isfinite(errors).all() or errors.max() > .001:
            return None
        vertices = processor.mesh_vertices_m
        if vertices is None or vertices.shape != (778, 3) or not np.isfinite(vertices).all():
            return None
        return np.asarray(vertices + offset, dtype=np.float32)
