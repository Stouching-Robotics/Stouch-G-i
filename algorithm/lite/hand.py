"""Pure-numpy MANO forward kinematics + anatomy-aligned axis layer.

Direct ports of ``manotorch/manolayer.py`` (``ManoLayer``) and
``manotorch/axislayer.py`` (``AxisLayerFK``), with torch tensor ops replaced by
numpy.  Only the ``axisang`` / ``flat_hand_mean`` / ``center_idx=None`` config
used by the STM32 glove pipeline is supported.

Local model data comes from ``assets/hand/HAND_{RIGHT,LEFT}_PINKY_PLUS_2MM.npz``.
The runtime has no third-party Python package, ``chumpy``, or
``torch`` dependency.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Optional

import numpy as np
from common.resources import resolve_hand_assets_dir

from algorithm.lite.rotations import (
    axis_angle_to_matrix,
    euler_angles_to_matrix,
    matrix_to_euler_angles,
    rotation_to_axis_angle,
)

# Vertex ids sampled as finger tips (MANO original 778-vertex mesh).
#  right hand:  [745, 317, 444, 556, 673]
#  left hand:   [745, 317, 445, 556, 673]   (index finger tip vertex differs)
_RIGHT_TIPS = (745, 317, 444, 556, 673)
_LEFT_TIPS = (745, 317, 445, 556, 673)

# MANO native -> SNAP 21-joint ordering (same as manolayer).
_SNAP_REORDER = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
_PINKY_CHAIN = (17, 18, 19, 20)


def extend_pinky_joints(joints: np.ndarray, extra_length_m: float) -> np.ndarray:
    """Keep pinky MCP fixed and distribute extra arc length over 3 bones."""
    value = np.asarray(joints, dtype=np.float64).reshape(21, 3)
    if extra_length_m == 0.0:
        return value.copy()
    result = value.copy()
    chain = value[list(_PINKY_CHAIN)]
    vectors = np.diff(chain, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    total = float(np.sum(lengths))
    if total <= 1e-9:
        raise ValueError("HAND pinky has degenerate bone length")
    directions = vectors / lengths[:, None]
    target_lengths = lengths + float(extra_length_m) * lengths / total
    for index, (direction, length) in enumerate(
            zip(directions, target_lengths), start=1):
        result[_PINKY_CHAIN[index]] = (
            result[_PINKY_CHAIN[index - 1]] + direction * length)
    return result


def _load_npz(side: str, npz_path: str | os.PathLike) -> dict[str, np.ndarray]:
    side = side.upper()
    if side not in ("RIGHT", "LEFT"):
        raise ValueError(f"invalid HAND side: {side!r}")
    path = Path(npz_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"HAND model data missing: {path}")
    data = dict(np.load(path))
    expected = {
        "shapedirs": (778, 3, 10),
        "posedirs": (778, 3, 135),
        "v_template": (778, 3),
        "J_regressor": (16, 778),
        "weights": (778, 16),
        "kintree_table": (2, 16),
    }
    for key, shape in expected.items():
        if data.get(key) is None or data[key].shape != shape:
            raise ValueError(
                f"HAND npz {path} missing/invalid '{key}' "
                f"(expected {shape}, got {None if data.get(key) is None else data[key].shape})")
    return data


@dataclass
class HandOutput:
    """Numpy hand output for the fields the pipeline uses."""

    verts: np.ndarray          # (778, 3)
    joints: np.ndarray         # (21, 3)
    transforms_abs: np.ndarray  # (16, 4, 4)


class HandNumpy:
    """Local HAND forward layer (axis-angle, flat hand mean, no center shift)."""

    def __init__(self, side: str = "right", npz_path: str | os.PathLike = "assets/hand"):
        side = side.lower()
        if side not in ("left", "right"):
            raise ValueError(f"invalid HAND side: {side!r}")
        self.side = side
        npz_path = resolve_hand_assets_dir(npz_path)
        filename = f"HAND_{side.upper()}_PINKY_PLUS_2MM.npz"
        data = _load_npz(side.upper(), os.path.join(str(npz_path), filename))

        self.shapedirs = np.asarray(data["shapedirs"], dtype=np.float64)     # (778,3,10)
        self.posedirs = np.asarray(data["posedirs"], dtype=np.float64)       # (778,3,135)
        self.v_template = np.asarray(data["v_template"], dtype=np.float64)   # (778,3)
        self.J_regressor = np.asarray(data["J_regressor"], dtype=np.float64)  # (16,778)
        self.weights = np.asarray(data["weights"], dtype=np.float64)          # (778,16)
        self.kintree_parents = [int(v) for v in data["kintree_table"][0].tolist()]
        self._tips = _RIGHT_TIPS if side == "right" else _LEFT_TIPS
        derivative_kind = str(np.asarray(
            data.get("local_derivative_kind", "")).reshape(()))
        self.pinky_extra_length_m = float(np.asarray(
            data.get("pinky_extra_length_m", 0.0)).reshape(()))
        if derivative_kind != "pinky_plus_2mm" or not np.isclose(
                self.pinky_extra_length_m, 0.002, atol=1e-12):
            raise ValueError(
                f"local HAND asset {filename} is not the verified +2 mm derivative")

    # ------------------------------------------------------------------
    # Forward kinematics (single-sample batch, ported from ManoLayer)
    # ------------------------------------------------------------------
    def _skin(self, pose: np.ndarray, betas: np.ndarray) -> dict[str, np.ndarray]:
        """Compute global transforms / joints / verts for one hand pose."""
        shaped = self._shaped_vertices(betas)
        return self._skin_prepared(pose, shaped, self.J_regressor @ shaped,
                                   self.posedirs, self.weights, list(self._tips))

    def _shaped_vertices(self, betas: np.ndarray) -> np.ndarray:
        return self.v_template + np.einsum("ijc,c->ij", self.shapedirs, betas)

    @staticmethod
    def _skin_prepared(pose: np.ndarray, shaped: np.ndarray, J: np.ndarray,
                       posedirs: np.ndarray, weights: np.ndarray,
                       tip_rows: list[int] | slice) -> dict[str, np.ndarray]:
        # rotation_by_axisang: flat_hand_mean=True -> hands_mean is zeros.
        full_rots = axis_angle_to_matrix(pose)                     # (16,3,3)

        # ---- Pose blend shape ----
        root_rot = full_rots[0]                                     # (3,3)
        hand_rot = full_rots[1:]                                    # (15,3,3)
        rot_minus_mean_flat = (hand_rot - np.eye(3)).reshape(-1)    # (135,)
        B_P = np.einsum("ijc,c->ij", posedirs, rot_minus_mean_flat)

        # T_P = v_template + B_S + B_P         (Eq.2 in MANO)
        T_P = shaped + B_P

        # ---- Global rigid transformation G_k (Eq.4 in SMPL) ----
        root_j = J[0]
        root_transf = np.eye(4)
        root_transf[:3, :3] = root_rot
        root_transf[:3, 3] = root_j

        # Torch slices root off first (hand_rot = full_rots[:, 1:]) then indexes
        # [idx-1]; since full_rots already includes the root at row 0, indexing
        # the joint ids directly selects the same rows {1,4,7,10,13} etc.
        lev1_idxs = [1, 4, 7, 10, 13]
        lev2_idxs = [2, 5, 8, 11, 14]
        lev3_idxs = [3, 6, 9, 12, 15]
        lev1_rots = full_rots[lev1_idxs]                            # (5,3,3)
        lev2_rots = full_rots[lev2_idxs]
        lev3_rots = full_rots[lev3_idxs]
        lev1_j = J[lev1_idxs]
        lev2_j = J[lev2_idxs]
        lev3_j = J[lev3_idxs]

        def _rel_transform(rot: np.ndarray, j_rel: np.ndarray) -> np.ndarray:
            m = np.tile(np.eye(4), (rot.shape[0], 1, 1))
            m[:, :3, :3] = rot
            m[:, :3, 3] = j_rel
            return m

        lev1_j_rel = lev1_j - root_j
        lev1_flt = root_transf @ _rel_transform(lev1_rots, lev1_j_rel)      # (5,4,4)
        lev2_j_rel = lev2_j - lev1_j
        lev2_flt = lev1_flt @ _rel_transform(lev2_rots, lev2_j_rel)         # (5,4,4)
        lev3_j_rel = lev3_j - lev2_j
        lev3_flt = lev2_flt @ _rel_transform(lev3_rots, lev3_j_rel)         # (5,4,4)

        G_k = np.concatenate([root_transf[None], lev1_flt, lev2_flt, lev3_flt], axis=0)
        G_k = G_k[list((0, 1, 6, 11, 2, 7, 12, 3, 8, 13, 4, 9, 14, 5, 10, 15))]  # (16,4,4)

        # ---- G'_k and skinning (Eq.7 in SMPL) ----
        joint_js = np.concatenate([J, np.zeros((16, 1))], axis=1)            # (16,4)
        tmp2 = G_k @ joint_js[..., None]                                     # (16,4,1)
        G_prime_k = G_k - np.concatenate([np.zeros((16, 4, 3)), tmp2], axis=2)
        G_prime_k = np.transpose(G_prime_k, (1, 2, 0))                       # (4,4,16)

        T = G_prime_k @ weights.T
        T_P_homo = np.concatenate([T_P.T, np.ones((1, len(T_P)))], axis=0)
        verts = (T * T_P_homo[None]).sum(axis=1).T[:, :3]

        joints_ref = G_k[:, :3, 3]                                           # (16,3)

        # ---- Sample fingertips from vertices and reorder to SNAP ----
        tips = verts[tip_rows]                                              # (5,3)
        joints = np.concatenate([joints_ref, tips], axis=0)                  # (21,3)
        joints = joints[list(_SNAP_REORDER)]

        return {
            "verts": verts,
            "joints": joints,
            "transforms_abs": G_k,
        }

    def forward(self, pose: np.ndarray, betas: Optional[np.ndarray] = None) -> HandOutput:
        """Forward pass for a single hand.

        Args:
            pose: ``(16, 3)`` MANO joint rotations as axis-angle vectors.
            betas: ``(10,)`` hand shape parameters (zeros if omitted).

        Returns:
            :class:`HandOutput` with wrist-relative ``joints`` (21, 3) in metres.
        """
        pose = np.asarray(pose, dtype=np.float64).reshape(16, 3)
        if not np.all(np.isfinite(pose)):
            raise ValueError("HAND pose contains non-finite values")
        if betas is None:
            betas = np.zeros(10, dtype=np.float64)
        else:
            betas = np.asarray(betas, dtype=np.float64).reshape(10)
        result = self._skin(pose, betas)
        joints = extend_pinky_joints(
            result["joints"], self.pinky_extra_length_m)
        return HandOutput(
            verts=np.asarray(result["verts"], dtype=np.float32),
            joints=np.asarray(joints, dtype=np.float32),
            transforms_abs=np.asarray(result["transforms_abs"], dtype=np.float32),
        )

    def prepare_joint_evaluator(self, betas: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
        """Evaluate just the 21 keypoints for a fixed-shape calibration fit."""
        shaped = self._shaped_vertices(np.asarray(betas, dtype=np.float64).reshape(10))
        rest_joints = self.J_regressor @ shaped
        # Joint regression needs the whole shaped template. Position-dependent
        # blend shapes and skinning only need the five MANO fingertip rows.
        tips = list(self._tips)
        shaped_tips = shaped[tips]
        tip_posedirs = self.posedirs[tips]
        tip_weights = self.weights[tips]

        def evaluate(pose: np.ndarray) -> np.ndarray:
            pose = np.asarray(pose, dtype=np.float64).reshape(16, 3)
            if not np.all(np.isfinite(pose)):
                raise ValueError("HAND pose contains non-finite values")
            result = self._skin_prepared(pose, shaped_tips, rest_joints,
                                         tip_posedirs, tip_weights, slice(None))
            joints = extend_pinky_joints(result["joints"], self.pinky_extra_length_m)
            return np.asarray(joints, dtype=np.float32)

        return evaluate


class AxisLayerFKNumPy:
    """Anatomy-aligned axis layer (port of ``manotorch/axislayer.AxisLayerFK``)."""

    # ManoLayer joint index -> parent joint index, constant in manotorch.
    transf_parent_mapping = [0, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14]

    # SNAP 21-joint indices used by the AxisAdaptiveLayer axis extraction.
    _JOINTS_MAPPING = [5, 6, 7, 9, 10, 11, 17, 18, 19, 13, 14, 15, 1, 2, 3]
    _PARENT_JOINTS_MAPPING = [0, 5, 6, 0, 9, 10, 0, 17, 18, 0, 13, 14, 0, 1, 2]

    def __init__(self, side: str = "right", mano: Optional[HandNumpy] = None,
                 npz_path: str | os.PathLike = "assets/hand"):
        side = side.lower()
        if side not in ("left", "right"):
            raise ValueError(f"invalid MANO side: {side!r}")
        self.side = side
        if mano is None:
            mano = HandNumpy(side=side, npz_path=npz_path)
        self._mano = mano

        # Template (rest pose) MANO forward -> joints + absolute transforms.
        zero_pose = np.zeros((16, 3), dtype=np.float64)
        tmpl = mano._skin(zero_pose, np.zeros(10, dtype=np.float64))
        tmpl_joints = tmpl["joints"]                  # (21, 3)
        tmpl_transf_abs = tmpl["transforms_abs"]      # (16, 4, 4)

        # AxisAdaptiveLayer axis extraction.
        parent = np.asarray(self._PARENT_JOINTS_MAPPING)
        child = np.asarray(self._JOINTS_MAPPING)
        b_axis = tmpl_joints[parent] - tmpl_joints[child]                # (15,3)
        b_axis = (tmpl_transf_abs[1:, :3, :3].transpose(0, 2, 1) @ b_axis[..., None])[..., 0]
        b_axis_init = np.array([1.0, 0.0, 0.0] if side == "right" else [-1.0, 0.0, 0.0])
        b_axis = np.concatenate([b_axis_init[None], b_axis], axis=0)     # (16,3)

        if side == "right":
            up_axis_base = np.concatenate([
                np.tile([0.0, 1.0, 0.0], (13, 1)), np.tile([1.0, 1.0, 1.0], (3, 1))])
        else:
            up_axis_base = np.concatenate([
                np.tile([0.0, 1.0, 0.0], (13, 1)), np.tile([-1.0, 1.0, 1.0], (3, 1))])

        l_axis = np.cross(b_axis, up_axis_base)
        u_axis = np.cross(l_axis, b_axis)
        b_axis /= np.linalg.norm(b_axis, axis=1, keepdims=True)
        u_axis /= np.linalg.norm(u_axis, axis=1, keepdims=True)
        l_axis /= np.linalg.norm(l_axis, axis=1, keepdims=True)

        # TMPL_R_p_a: anatomy-aligned basis expressed in the template parent frame.
        self.TMPL_R_p_a = np.stack([b_axis, u_axis, l_axis], axis=-1).astype(np.float64)
        self._parent_ids = np.asarray(self.transf_parent_mapping, dtype=int)

    def forward(self, transf: np.ndarray):
        """Extract anatomy-aligned Euler angles from MANO global transforms.

        Args:
            transf: ``(16, 4, 4)`` MANO joint global transforms.

        Returns:
            ``(T_g_a, Ra_tmplchd_chd, ee)`` where ``ee`` is ``(16, 3)``
            anatomy-aligned Euler angles in radians.
        """
        T_g_p = np.asarray(transf, dtype=np.float64)
        R_g_p = T_g_p[:, :3, :3]
        R_g_a = R_g_p @ self.TMPL_R_p_a                                 # (16,3,3)
        T_g_a = np.concatenate([R_g_a, T_g_p[:, :3, 3:]], axis=2)        # (16,3,4)
        T_g_a = np.concatenate([T_g_a, np.zeros((16, 1, 4))], axis=1)   # (16,4,4)

        parent = self._parent_ids
        Ta_par_chd = np.transpose(T_g_a[parent], (0, 2, 1)) @ T_g_a      # (16,4,4)
        Ra_par_chd = Ta_par_chd[:, :3, :3]                              # (16,3,3)

        Ra_par_tmplchd = np.transpose(self.TMPL_R_p_a[parent], (0, 2, 1)) @ self.TMPL_R_p_a
        Ra_chd_tmplchd = np.transpose(Ra_par_chd, (0, 2, 1)) @ Ra_par_tmplchd
        Ra_tmplchd_chd = np.transpose(Ra_chd_tmplchd, (0, 2, 1))        # (16,3,3)

        ee = matrix_to_euler_angles(Ra_tmplchd_chd, convention="XYZ")    # (16,3)
        return T_g_a, Ra_tmplchd_chd, ee

    def compose(self, angles: np.ndarray) -> np.ndarray:
        """Compose MANO pose (rotvecs) from anatomy-aligned Euler angles.

        Args:
            angles: ``(16, 3)`` anatomy-aligned Euler angles in radians.

        Returns:
            ``(16, 3)`` MANO joint axis-angle vectors.
        """
        ee_tmplchd_chd = np.asarray(angles, dtype=np.float64)
        Ra_tmplchd_chd = euler_angles_to_matrix(ee_tmplchd_chd, convention="XYZ")  # (16,3,3)

        parent = self._parent_ids
        Ra_par_tmplchd = np.transpose(self.TMPL_R_p_a[parent], (0, 2, 1)) @ self.TMPL_R_p_a
        Ra_par_chd = Ra_par_tmplchd @ Ra_tmplchd_chd                    # (16,3,3)

        # Chains (same level structure as the forward layer).
        lev1_idxs = [1, 4, 7, 10, 13]
        lev2_idxs = [2, 5, 8, 11, 14]
        lev3_idxs = [3, 6, 9, 12, 15]
        lev1_rots = Ra_par_chd[lev1_idxs]                               # (5,3,3)
        lev2_rots = Ra_par_chd[lev2_idxs]
        lev3_rots = Ra_par_chd[lev3_idxs]

        lev1_rot_chains = Ra_par_chd[0:1] @ lev1_rots                   # (5,3,3)
        lev2_rot_chains = lev1_rot_chains @ lev2_rots
        lev3_rot_chains = lev2_rot_chains @ lev3_rots
        R_g_a = np.concatenate(
            [Ra_par_chd[0:1], lev1_rot_chains, lev2_rot_chains, lev3_rot_chains], axis=0)
        R_g_a = R_g_a[list((0, 1, 6, 11, 2, 7, 12, 3, 8, 13, 4, 9, 14, 5, 10, 15))]

        R_g_p = R_g_a @ np.transpose(self.TMPL_R_p_a, (0, 2, 1))        # (16,3,3)
        Rp_par_chd = np.transpose(R_g_p[parent], (0, 2, 1)) @ R_g_p     # (16,3,3)
        aa_p_par_chd = rotation_to_axis_angle(Rp_par_chd)               # (16,3)
        return aa_p_par_chd
