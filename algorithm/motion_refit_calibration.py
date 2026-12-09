"""Fit fixed source-motion calibration from current logical IMU captures.

The numerical core is shared with the offline recording builder. Production
calibration uses measured neutral/contact captures directly, without recording
windows or invented timestamps. No files, bindings, hardware, or GUI are changed.
"""
from __future__ import annotations

import copy
import hashlib
import json

import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.spatial.transform import Rotation as R

from algorithm.lite.calibration import Raw2MANOCalibratorNumPy
from algorithm.lite.hand import HandNumpy
from algorithm.lite.sensor_motion_refit import (
    SensorMotionRefit, ROOT_TWIST_POLICY, ROOT_TWIST_WEIGHTS,
    root_tangent_axes_from_joints, map_root_rotations, _validated_root_tangents,
)
from common.calibration_root import (ROOT_METHOD_FULL, ROOT_METHOD_SIMPLIFIED,
                                     PRIOR_SOURCE, PRIOR_COORDINATE_VERSION)
from common.calibration_limits import (
    ROOT_AXIS_RESIDUAL_LIMIT_DEG, RETURN_OPEN_INPUT_LIMIT_DEG,
    RETURN_OPEN_OUTPUT_LIMIT_DEG,
)
from common.enums import MoCapHandIDEnum
from common.constants import mano_model_pose_0

SCHEMA = "stouch-sensor-motion-refit-v1"
NAMES = ("index", "middle", "ring", "little", "thumb")
CHAINS = np.array([[1, 2, 3], [4, 5, 6], [10, 11, 12], [7, 8, 9], [13, 14, 15]])
HINGES = CHAINS[:, 1:].ravel()
TIPS = (8, 12, 16, 20)
LIMITS = np.tile([-.35, 2.6], (10, 1))
CLEARANCE_M = .004
SAMPLES_SCHEMA = "stouch-motion-calibration-samples-v1"
MAX_CAPTURE_P95_GAP_MM = 12.
CALIBRATION_POLICY = 'installation-neutral-verified-v1'
# Public aliases retained for existing callers.
ROOT_RESIDUAL_LIMIT_DEG = ROOT_AXIS_RESIDUAL_LIMIT_DEG
RETURN_OPEN_LIMIT_DEG = RETURN_OPEN_OUTPUT_LIMIT_DEG


def joint_description(joint, chinese=False):
    if joint == 0:
        return '手腕' if chinese else 'wrist'
    names = {1: ('食指', 'index'), 4: ('中指', 'middle'), 7: ('小指', 'little'),
             10: ('无名指', 'ring'), 13: ('拇指', 'thumb')}
    root = 1 + ((int(joint) - 1) // 3) * 3
    segment = int(joint) - root
    return (names[root][0] + ('根部', '中节', '末节')[segment] if chinese else
            names[root][1] + ' ' + ('root', 'middle', 'distal')[segment])


class CalibrationGuidanceError(ValueError):
    """Keep stable SDK detail and an actionable localized UI explanation."""
    def __init__(self, english, chinese, retry_steps):
        super().__init__(english)
        self.english = english
        self.chinese = chinese
        self.retry_steps = tuple(retry_steps)

    @property
    def user_message(self):
        from common.i18n import L
        return L(self.chinese, self.english)


def validate_root_motion_quality(quality_report):
    """Check the wrist fit only; per-finger mapper quality is diagnostic."""
    root = quality_report.get('root', {}) if isinstance(quality_report, dict) else {}
    if not isinstance(root, dict):
        raise ValueError('Root calibration quality is missing; repeat the root captures')

    method = root.get('method', ROOT_METHOD_FULL)
    if method == ROOT_METHOD_SIMPLIFIED:
        def finite_number(value):
            return (not isinstance(value, (bool, np.bool_))
                    and isinstance(value, (int, float, np.number))
                    and np.isfinite(value))

        angles = root.get('measured_angles_deg')
        residual = root.get('max_residual_deg')
        raw = root.get('raw_prior_residual_deg')
        rank = root.get('measured_axis_rank')
        if (isinstance(rank, (bool, np.bool_)) or rank != 1
                or root.get('used_poses') != ['z_rot_pose_1']
                or not isinstance(angles, dict) or set(angles) != {'z_rot_pose_1'}
                or not finite_number(angles.get('z_rot_pose_1'))
                or not 20 <= angles['z_rot_pose_1'] <= 160
                or not finite_number(residual) or not 0 <= residual <= ROOT_RESIDUAL_LIMIT_DEG
                or not finite_number(raw) or not 0 <= raw <= ROOT_RESIDUAL_LIMIT_DEG
                or abs(float(raw) - float(residual)) > 1e-6
                or root.get('prior_source') != PRIOR_SOURCE
                or root.get('prior_coordinate_version') != PRIOR_COORDINATE_VERSION
                or root.get('independent_axes_validated') is not False):
            raise ValueError('Simplified root calibration quality is missing or invalid; repeat root captures')
        return dict(passed=True, method=method, eligibility_scope='wrist-prior-assisted',
                    checked_imu_ids=[0], warning_imu_ids=[], measured_axis_rank=1,
                    independent_axes_validated=False, max_residual_deg=float(residual),
                    raw_prior_residual_deg=float(raw), prior_source=PRIOR_SOURCE,
                    prior_coordinate_version=PRIOR_COORDINATE_VERSION,
                    residual_limit_deg=ROOT_RESIDUAL_LIMIT_DEG)
    if method != ROOT_METHOD_FULL:
        raise ValueError(f'Unknown root calibration method: {method!r}')

    def wrist_value(key):
        try:
            value = root[key][0]
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
                raise ValueError
            value = float(value)
            if not np.isfinite(value) or value < 0:
                raise ValueError
            return value
        except (KeyError, IndexError, TypeError, ValueError):
            raise ValueError('Wrist root calibration quality is missing or invalid; repeat the root captures') from None

    rank = wrist_value('per_imu_axis_rank')
    wrist_value('per_imu_offset_deg')
    wrist_residual = wrist_value('per_imu_fit_residual_deg')
    if rank not in (2, 3):
        raise CalibrationGuidanceError(
            'Root calibration rejected: independent rotation directions missing for the wrist. '
            'Recapture root poses, then compute root again.',
            '根标定缺少手腕的独立旋转方向。请重采根标定姿势，再计算根标定。',
            ('root_level', 'root_up', 'root_down', 'root_roll', 'root_yaw', 'root_compute'))
    overall = root.get('max_residual_deg')
    if (isinstance(overall, (bool, np.bool_)) or not isinstance(overall, (int, float, np.number))
            or not np.isfinite(overall) or overall < 0):
        raise ValueError('Root calibration quality is missing; repeat the root captures')
    if overall > ROOT_RESIDUAL_LIMIT_DEG or wrist_residual > ROOT_RESIDUAL_LIMIT_DEG:
        raise CalibrationGuidanceError(
            f'Root calibration rejected: wrist axis residual {wrist_residual:.1f} deg, '
            f'overall residual {overall:.1f} deg exceeds {ROOT_RESIDUAL_LIMIT_DEG:g} deg. '
            'Repeat root poses, then compute root again.',
            f'根标定未通过：手腕或整体轴残差超过 {ROOT_RESIDUAL_LIMIT_DEG:g}°。请重采根标定姿势，再计算根标定。',
            ('root_level', 'root_up', 'root_down', 'root_roll', 'root_yaw', 'root_compute'))
    return dict(passed=True, eligibility_scope='wrist-only', checked_imu_ids=[0],
                warning_imu_ids=[], max_residual_deg=float(overall),
                wrist_axis_rank=int(rank), wrist_residual_deg=wrist_residual,
                residual_limit_deg=ROOT_RESIDUAL_LIMIT_DEG,
                overall_residual_limit_deg=ROOT_RESIDUAL_LIMIT_DEG)


def array(value, shape, name):
    a = np.asarray(value, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite with shape {shape}")
    return a


def sha(data):
    return hashlib.sha256(data).hexdigest()


def native_poses(cal, quaternions):
    """Pre-projection MANO locals, with the existing mapped root copied exactly."""
    raw, old = [], []
    for q in quaternions:
        rotations = R.from_quat(q)
        source = cal.get_mano_param(rotations, map_to_world=True)
        pose = cal.get_unprojected_mano_param(rotations, map_to_world=True)
        if not np.array_equal(pose[0], source[0]):
            raise ValueError("Unprojected mapper changed existing source-root semantics")
        raw.append(pose)
        old.append(source)
    return np.asarray(raw), np.asarray(old)


def mean_pose(poses):
    return np.array([R.from_rotvec(poses[:, j]).mean().as_rotvec() for j in range(16)])


def hinge_angle(m):
    return np.arctan2(m[..., 1, 0] - m[..., 0, 1], m[..., 0, 0] + m[..., 1, 1])


def neutral_target(cal, basis):
    # The installation capture has a declared full-pose label. Root-stage
    # _base_quat is a different observation and must never define this target.
    # Moving its projected distal orientation into the root deforms the very
    # open pose that installation calibration was intended to preserve.
    return np.asarray(mano_model_pose_0, dtype=float).reshape(16, 3).copy()


class FitModel:
    """Cached, batched version of the fixed runtime formula for offline fitting."""
    def __init__(self, raw, neutral, target, basis, axes, transfer,
                 root_tangent_axes=None, *, legacy_twist=False):
        self.raw, self.c, self.axes, self.transfer = raw, basis, axes, transfer
        self.tangents = None if legacy_twist else _validated_root_tangents(root_tangent_axes)
        self.m = R.from_rotvec(raw.reshape(-1, 3)).as_matrix().reshape(-1, 16, 3, 3)
        self.n, self.t = R.from_rotvec(neutral).as_matrix(), R.from_rotvec(target).as_matrix()
        self.logs = R.from_matrix((basis.transpose(0, 2, 1) @ (self.m @ self.n.transpose(0, 2, 1)) @ basis).reshape(-1, 3, 3)).as_rotvec().reshape(-1, 16, 3)
        self.angles0 = hinge_angle(basis.transpose(0, 2, 1) @ self.t @ basis)

    def apply(self, x, indices=None):
        if indices is None:
            indices = np.arange(len(self.m))
        mats, logs = self.m[indices], self.logs[indices]
        out = np.broadcast_to(self.t, (len(indices), 16, 3, 3)).copy()
        rotations = R.from_rotvec(x[:15].reshape(5, 3)).as_matrix()
        gains = np.exp(x[15:20])
        for k, (j1, j2, j3) in enumerate(CHAINS):
            for offset, j in enumerate((j2, j3)):
                h = 2 * k + offset
                theta = np.clip((logs[:, j] @ self.axes[j]) * np.exp(x[20 + h]) + self.angles0[j], *LIMITS[h])
                v = np.zeros((len(indices), 3)); v[:, 2] = theta
                out[:, j] = self.c[j] @ R.from_rotvec(v).as_matrix() @ self.c[j].T
        out[:, CHAINS[:, 0]], _, _, _ = map_root_rotations(
            mats, self.n, self.t, self.c, out, rotations, gains,
            self.transfer, self.tangents)
        result = R.from_matrix(out.reshape(-1, 3, 3)).as_rotvec().reshape(-1, 16, 3)
        result[:, 0] = self.raw[indices, 0]
        return result


def finite_jacobian(function, x):
    f = function(x)
    columns = []
    for k in range(len(x)):
        z = x.copy(); z[k] += 1e-4
        columns.append((function(z) - f) / 1e-4)
    return np.array(columns).T


def _joint_evaluator(hand, shape):
    prepare = getattr(hand, "prepare_joint_evaluator", None)
    if prepare is not None:
        return prepare(shape)
    return lambda pose: hand.forward(pose, shape).joints


def fit_native_poses(raw, source_poses, indices, shape, basis, target, side,
                     source_dependency, *, hand=None, optimizer=None, jacobian=None):
    """Fit fixed source parameters from native poses and explicit sample indices.

    No recording, time windows, IO, or gesture selection enters this core. Indices
    list neutral/PCA samples and three fit samples per ordered contact class.
    """
    optimizer = least_squares if optimizer is None else optimizer
    jacobian = finite_jacobian if jacobian is None else jacobian
    neutral = mean_pose(raw[indices["neutral"]])
    matrices = R.from_rotvec(raw.reshape(-1, 3)).as_matrix().reshape(-1, 16, 3, 3)
    nm = R.from_rotvec(neutral).as_matrix()
    logs = R.from_matrix((basis.transpose(0, 2, 1) @ (matrices @ nm.transpose(0, 2, 1)) @ basis).reshape(-1, 3, 3)).as_rotvec().reshape(-1, 16, 3)
    axes = np.tile([0., 0., 1.], (16, 1)); ratios = {}; pca = {}
    for j in HINGES:
        _, singular, vectors = np.linalg.svd(logs[indices["pca"], j], full_matrices=False)
        axis = vectors[0] * (1 if vectors[0, 2] >= 0 else -1)
        ratio = float(singular[0] ** 2 / max(np.sum(singular ** 2), 1e-10))
        trust = float(np.clip((ratio - .6) / .3, 0, 1))
        candidate = (1 - trust) * axes[j] + trust * axis
        axes[j] = candidate / np.linalg.norm(candidate)
        ratios[int(j)] = ratio
        pca[str(j)] = {"energy_fraction": ratio, "trust": trust, "singular_values_rad": singular.tolist(),
                       "principal_axis": axis.tolist(), "blended_axis": axes[j].tolist()}
    # Full-chain swing transfer amplifies distal axial error at the root.
    # V2 obtains root swing exclusively from the root sensor; PCA is retained
    # for distal hinge extraction, which is a separate calibration parameter.
    transfer = np.zeros(5)
    hand = HandNumpy(side) if hand is None else hand
    joints = _joint_evaluator(hand, shape)
    root_tangents = root_tangent_axes_from_joints(
        hand.forward(np.zeros((16, 3)), np.zeros(10)).joints)
    model = FitModel(raw, neutral, target, basis, axes, transfer, root_tangents)
    chosen = indices["fit"]; labels = np.repeat(np.arange(4), 3)
    initial = model.apply(np.zeros(30), chosen)
    directions = []
    for k in range(4):
        pose = initial[3 * k + 1].copy(); pose[0] = 0
        j = joints(pose)
        delta = j[TIPS[k]] - j[4]
        directions.append(delta / max(np.linalg.norm(delta), 1e-9))
    directions = np.array(directions)
    def residual(x):
        errors = []
        for pose, label in zip(model.apply(x, chosen), labels):
            pose[0] = 0
            j = joints(pose)
            errors.extend((j[TIPS[label]] - j[4] - directions[label] * .003) / .002)
        return np.r_[errors, x[:15] / np.radians(30), x[15:20] / .3, x[20:] / .3]
    bounds = (np.r_[np.full(15, -np.radians(45)), np.full(15, np.log(.5))],
              np.r_[np.full(15, np.radians(45)), np.full(15, np.log(1.8))])
    fit = optimizer(residual, np.zeros(30), jac=lambda x: jacobian(residual, x),
                        bounds=bounds, max_nfev=120, ftol=1e-7, xtol=1e-7, gtol=1e-6)
    if not fit.success:
        raise ValueError(f"Source-motion fit did not converge: {fit.message}")
    profile = {"schema": SCHEMA, "side": side, "source_dependency": source_dependency,
        "basis": basis.tolist(), "neutral_input_pose": neutral.tolist(), "neutral_target_pose": target.tolist(),
        "hinge_axes": axes.tolist(), "root_axis_rotvec": fit.x[:15].reshape(5, 3).tolist(),
        "root_gains": np.exp(fit.x[15:20]).tolist(), "hinge_gains": np.exp(fit.x[20:]).tolist(),
        "transfer_weights": transfer.tolist(), "hinge_limits_rad": LIMITS.tolist(),
        "root_tangent_axes": root_tangents.tolist(), "root_twist_policy": ROOT_TWIST_POLICY,
        "root_twist_weights": list(ROOT_TWIST_WEIGHTS)}
    output = model.apply(fit.x)
    runtime = SensorMotionRefit(profile, side)
    public = runtime.apply_batch(raw)
    error = (R.from_rotvec(public.reshape(-1, 3)) * R.from_rotvec(output.reshape(-1, 3)).inv()).magnitude().max()
    if error > 1e-8 or not np.array_equal(public[:, 0], raw[:, 0]):
        raise ValueError("Builder and runtime source formulas disagree")
    profile["quality"] = {"fit_success": True, "nfev": int(fit.nfev), "cost": float(fit.cost),
        "pca": pca, "builder_runtime_max_angle_error_rad": float(error),
        "parameter_bounds": {"root_axis_component_deg": [-45., 45.], "root_axis_total_deg_max": 80.,
                             "root_gain": [.5, 1.8], "hinge_gain": [.5, 1.8], "hinge_rad": [-.35, 2.6]},
        "fixed_fit_residual": {"target_gap_m": .003, "position_scale_m": .002,
                               "root_axis_regularization_deg": 30., "log_gain_regularization": .3},
        "shape_optimized": False, "shape_params_fixed": np.asarray(shape).tolist(),
        "physical_accuracy_claimed": False, "root_twist_policy": ROOT_TWIST_POLICY}
    return profile, output, source_poses, indices, raw


def pair_dofs(pose, basis, finger):
    values = []
    matrices = R.from_rotvec(pose).as_matrix()
    for k in (finger, 4):
        j1, j2, j3 = CHAINS[k]
        values.extend(R.from_matrix(basis[j1].T @ matrices[j1] @ basis[j1]).as_rotvec())
        values.extend(hinge_angle(basis[j].T @ matrices[j] @ basis[j]) for j in (j2, j3))
    return np.asarray(values)


def pose_from_pair(values, anchor, basis, finger):
    pose = anchor.copy()
    for offset, k in ((0, finger), (5, 4)):
        j1, j2, j3 = CHAINS[k]
        pose[j1] = R.from_matrix(basis[j1] @ R.from_rotvec(values[offset:offset + 3]).as_matrix() @ basis[j1].T).as_rotvec()
        for d, j in enumerate((j2, j3)):
            pose[j] = R.from_matrix(basis[j] @ R.from_rotvec([0, 0, values[offset + 3 + d]]).as_matrix() @ basis[j].T).as_rotvec()
    return pose


def author_contact_target(anchor, hand, shape, basis, finger, *, optimizer=None, jacobian=None):
    """Close both tips at their midpoint in 10 hinged DOFs, then open 4 mm."""
    optimizer = least_squares if optimizer is None else optimizer
    jacobian = finite_jacobian if jacobian is None else jacobian
    anchor = array(anchor, (16, 3), "anchor").copy()
    anchor[0] = 0
    initial = pair_dofs(anchor, basis, finger)
    tips = [TIPS[finger], 4]
    joints = _joint_evaluator(hand, shape)
    initial_j = joints(anchor)[tips]
    midpoint = np.mean(initial_j, axis=0)
    def residual(values):
        pose = pose_from_pair(values, anchor, basis, finger)
        j = joints(pose)[tips]
        return np.r_[(j - midpoint).ravel() / .00005, (values - initial) / np.radians(30)]
    low, high = initial - np.radians(40), initial + np.radians(40)
    for i in (3, 4, 8, 9):
        low[i], high[i] = -.35, 2.6
    fit = optimizer(residual, np.clip(initial, low, high), jac=lambda x: jacobian(residual, x),
                        bounds=(low, high), max_nfev=120, ftol=1e-9, xtol=1e-9, gtol=1e-7)
    closed = pose_from_pair(fit.x, anchor, basis, finger)
    closed_j = joints(closed)[tips]
    closed_gap = float(np.linalg.norm(closed_j[0] - closed_j[1]))
    if not fit.success or np.max(np.linalg.norm(closed_j - midpoint, axis=1)) > .0001:
        raise ValueError(f"{NAMES[finger]} midpoint closure failed (gap {closed_gap * 1000:.3f} mm)")
    hinge_indices = [3, 4, 8, 9]
    maximum = min(np.radians(12), float(np.min(fit.x[hinge_indices] + .35)))
    def opened(angle):
        values = fit.x.copy(); values[hinge_indices] -= angle
        return pose_from_pair(values, anchor, basis, finger)
    def gap_error(angle):
        j = joints(opened(angle))[tips]
        return float(np.linalg.norm(j[0] - j[1])) - CLEARANCE_M
    previous, f_previous = 0., gap_error(0.)
    opening = None
    for candidate in np.linspace(0., maximum, 73)[1:]:
        f_candidate = gap_error(candidate)
        if f_previous <= 0 <= f_candidate:
            opening = brentq(gap_error, previous, float(candidate), xtol=1e-10)
            break
        previous, f_previous = float(candidate), f_candidate
    if opening is None or opening <= 0:
        raise ValueError(f"{NAMES[finger]} cannot obtain 4 mm clearance by common opening within 12 degrees")
    target = opened(opening)
    target_j = joints(target)[tips]
    gap_vector = target_j[0] - target_j[1]
    if abs(np.linalg.norm(gap_vector) - CLEARANCE_M) > 1e-6:
        raise ValueError("Authored clearance missed 4 mm tolerance")
    report = {"closed_gap_m": closed_gap, "closed_midpoint_error_m": float(np.max(np.linalg.norm(closed_j - midpoint, axis=1))),
        "midpoint_m": midpoint.tolist(), "opening_deg": float(np.degrees(opening)),
        "opening_semantics": "subtract same positive angle from both last-two-joint bends on both paired chains",
        "target_gap_m": float(np.linalg.norm(gap_vector)), "optimizer_nfev": int(fit.nfev),
        "closed_pair_dofs": fit.x.tolist(), "shape_optimized": False,
        "boundary": "Local fingertip separation only; not full mesh collision detection"}
    return {"anchor_pose": anchor.tolist(), "target_pose": target.tolist(),
            "clearance_vector_m": gap_vector.tolist(), "full_deg": 12., "zero_deg": 28., "report": report}


def validate_fallback(fallback, profile, hand, shape):
    if set(fallback.get("gestures", {})) != set(NAMES[:4]) or fallback.get("clearance_m") != CLEARANCE_M:
        raise ValueError("Fallback needs exactly four gestures and 4 mm clearance")
    joints = _joint_evaluator(hand, shape)
    basis = np.asarray(profile["basis"])
    for k, name in enumerate(NAMES[:4]):
        g = fallback["gestures"][name]
        a, b = array(g["anchor_pose"], (16, 3), "anchor"), array(g["target_pose"], (16, 3), "target")
        for pose in (a, b):
            if np.any(pose[0] != 0):
                raise ValueError("Fallback root must be zero")
            matrices = basis[HINGES].transpose(0, 2, 1) @ R.from_rotvec(pose[HINGES]).as_matrix() @ basis[HINGES]
            angles = hinge_angle(matrices)
            h = np.zeros((10, 3)); h[:, 2] = angles
            if not np.allclose(matrices, R.from_rotvec(h).as_matrix(), atol=1e-7, rtol=0):
                raise ValueError("Fallback distal joints must be pure hinges")
            if np.any(angles < LIMITS[:, 0] - 1e-8) or np.any(angles > LIMITS[:, 1] + 1e-8):
                raise ValueError("Fallback hinge limits violated")
        paired = set(CHAINS[k]) | set(CHAINS[4])
        other = sorted(set(range(16)) - paired)
        if not np.array_equal(a[other], b[other]):
            raise ValueError("Fallback target changed unrelated fingers")
        j = joints(b)
        v = j[TIPS[k]] - j[4]
        if (abs(np.linalg.norm(v) - CLEARANCE_M) > 1e-6
                or not np.allclose(v, array(g["clearance_vector_m"], (3,), "clearance vector"), atol=1e-7, rtol=0)):
            raise ValueError("Fallback signed clearance vector is invalid")
        if not 0 < g["report"]["opening_deg"] <= 12.:
            raise ValueError("Fallback opening must be positive and within 12 degrees")


def evaluate_holds(poses, source, data, indices, hand, shape, roles=("train", "repeat")):
    evaluate = _joint_evaluator(hand, shape)

    def joints(p):
        p = p.copy(); p[0] = 0
        return evaluate(p)
    result = {}
    for role in roles:
        result[role] = {}
        for k, name in enumerate(NAMES[:4]):
            ids = indices[role][name]
            entry = {"count": len(ids)}
            for label, values in (("source_off", source), ("refit_off", poses)):
                gaps = [np.linalg.norm((j := joints(values[i]))[TIPS[k]] - j[4]) * 1000 for i in ids]
                entry[label] = {"mean_gap_mm": float(np.mean(gaps)), "p95_gap_mm": float(np.percentile(gaps, 95))}
            result[role][name] = entry
    return result


def _capture_array(value, name, minimum, *, allow_mean=False):
    try:
        captures = np.array(value, dtype=np.float64, copy=True)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must contain finite unit logical xyzw captures") from exc
    if allow_mean and captures.shape == (16, 4):
        captures = captures[None]
    if (captures.ndim != 3 or captures.shape[1:] != (16, 4)
            or len(captures) < minimum or not np.isfinite(captures).all()):
        raise ValueError(f"{name} requires at least {minimum} finite (16, 4) captures")
    if np.any(np.abs(np.linalg.norm(captures, axis=-1) - 1.) > 1e-4):
        raise ValueError(f"{name} must contain unit logical xyzw quaternions")
    return captures


def _capture_indices(neutral, contacts):
    """Keep all capture measurements and address them without fake record time."""
    indices = {"neutral": np.arange(len(neutral)), "train": {}}
    offset = len(neutral)
    for name in NAMES[:4]:
        indices["train"][name] = np.arange(offset, offset + len(contacts[name]))
        offset += len(contacts[name])
    indices["pca"] = np.arange(offset)
    indices["fit"] = np.concatenate([
        ids[np.linspace(0, len(ids) - 1, 3).astype(int)]
        for ids in indices["train"].values()])
    return indices


def enhance_contact_payload(installation: dict, contact_payload: dict, side: str,
                            hardware_id: str, neutral_xyzw, contacts_xyzw: dict) -> dict:
    """Return a fresh contact payload with a profile fit from this calibration.

    Inputs are filtered, already-logical xyzw measurements, with no remapping.
    Neutral accepts one rotation mean or a full capture series; each of the four
    contacts requires at least three actual measurements. Rejection is atomic:
    no argument is changed and no partial profile is returned on fit failure.
    This is a model-space calibration check, not physical accuracy validation.
    """
    if side not in ("left", "right"):
        raise ValueError("Calibration side must be left or right")
    if not isinstance(hardware_id, str) or not hardware_id.strip():
        raise ValueError("Current mapping-aware calibration hardware_id is required")
    if not isinstance(installation, dict):
        raise ValueError("Installation calibration must be a dictionary")
    if (not isinstance(contact_payload, dict)
            or contact_payload.get("mode") != "contact_constraints_v1"):
        raise ValueError("Contact payload must contain contact_constraints_v1")
    if "gesture_retarget" in contact_payload:
        raise ValueError("Fresh contact payload must not contain gesture_retarget")
    shape = array(contact_payload.get("params"), (10,), "fixed shape")
    if np.any(shape != 0.):
        raise ValueError("Source-motion calibration requires zero fixed shape")
    neutral = _capture_array(neutral_xyzw, "neutral", 1, allow_mean=True)
    if not isinstance(contacts_xyzw, dict) or set(contacts_xyzw) != set(NAMES[:4]):
        raise ValueError("Contacts must name exactly index/middle/ring/little")
    contacts = {name: _capture_array(contacts_xyzw[name], f"contact/{name}", 3)
                for name in NAMES[:4]}
    # decode may retain nested metadata; give it its own snapshot as well.
    cal = Raw2MANOCalibratorNumPy.decode(
        copy.deepcopy(installation), expected_side=MoCapHandIDEnum(side),
        expected_hardware_id=hardware_id)
    if not cal.local_inst_calibrated or not cal.installation_calibration_id:
        raise ValueError("A completed current installation calibration is required")
    if contact_payload.get("depends_on") != cal.dependency_token:
        raise ValueError("Contact dependency does not match current installation")
    root_quality = validate_root_motion_quality(cal.quality_report)

    quaternions = np.concatenate([neutral, *contacts.values()])
    indices = _capture_indices(neutral, contacts)
    raw, source_poses = native_poses(cal, quaternions)
    basis = cal._axislayer.TMPL_R_p_a.copy()
    hand = HandNumpy(side)
    profile, output, _, _, _ = fit_native_poses(
        raw, source_poses, indices, shape, basis, neutral_target(cal, basis),
        side, cal.dependency_token, hand=hand)
    holds = evaluate_holds(output, source_poses, None,
                           {"captured": indices["train"]}, hand, shape,
                           roles=("captured",))["captured"]
    worst = max(hold["refit_off"]["p95_gap_mm"] for hold in holds.values())
    if not np.isfinite(worst) or worst > MAX_CAPTURE_P95_GAP_MM:
        bad_holds = tuple(name for name, hold in holds.items()
                          if not np.isfinite(hold['refit_off']['p95_gap_mm'])
                          or hold['refit_off']['p95_gap_mm'] > MAX_CAPTURE_P95_GAP_MM)
        raise CalibrationGuidanceError(
            f"Source-motion captured p95 gap {worst:.3f} mm exceeds {MAX_CAPTURE_P95_GAP_MM:g} mm; "
            f"recapture {', '.join(bad_holds)} and recompute",
            f"对指采样拟合间隙 {worst:.3f} mm 超限；请重采失败对指后重新计算。",
            tuple(f'contact_{name}' for name in bad_holds) + ('contact_compute',))
    profile["quality"].update(
        holds={"captured": holds}, worst_captured_p95_gap_mm=worst,
        max_allowed_captured_p95_gap_mm=MAX_CAPTURE_P95_GAP_MM,
        independent_repeat_validated=False)
    profile['calibration_policy'] = CALIBRATION_POLICY
    profile['quality']['root_eligibility'] = root_quality
    profile['quality']['return_open_validation'] = {'passed': False, 'status': 'required'}
    fallback = {"clearance_m": CLEARANCE_M,
                "neutral_pose": copy.deepcopy(profile["neutral_target_pose"]),
                "gestures": {}}
    for k, name in enumerate(NAMES[:4]):
        anchor = mean_pose(output[indices["train"][name]])
        anchor[0] = 0.
        try:
            gesture = author_contact_target(anchor, hand, shape, basis, k)
        except Exception as exc:
            zh = ("食指", "中指", "无名指", "小指")[k]
            raise CalibrationGuidanceError(
                f"{name} contact target failed: {exc}. Recapture {name} contact and recompute.",
                f"{zh}对指目标计算失败：{exc}。请只重采{zh}对指后重新计算。",
                (f"contact_{name}", "contact_compute")) from exc
        gesture["provenance"] = {
            "anchor_source": "rotation mean of all corrected calibration contact captures",
            "capture_count": len(contacts[name]),
            "target_source": "10 paired hinged DOFs: close both tips at their midpoint, then common distal opening"}
        fallback["gestures"][name] = gesture
    validate_fallback(fallback, profile, hand, shape)
    profile["contact_fallback"] = fallback
    profile["neutral_imu_xyzw"] = np.stack([
        R.from_quat(neutral[:, j]).mean().as_quat() for j in range(16)]).tolist()
    samples = {"schema": SAMPLES_SCHEMA, "side": side,
               "depends_on": cal.dependency_token,
               "neutral_xyzw": neutral.tolist(),
               "contacts_xyzw": {name: value.tolist() for name, value in contacts.items()}}
    counts = {"neutral": len(neutral),
              "contacts": {name: len(value) for name, value in contacts.items()}}
    hashes = {"neutral": sha(neutral.astype("<f8").tobytes()),
              "contacts": {name: sha(value.astype("<f8").tobytes())
                           for name, value in contacts.items()}}
    profile["provenance"] = {
        "source": "calibration-captures", "samples_schema": SAMPLES_SCHEMA,
        "sample_counts": counts, "sample_sha256": hashes,
        "sample_hash_format": "C-order little-endian float64 logical xyzw; captured signs preserved",
        "capture_sha256": sha(json.dumps(samples, sort_keys=True, separators=(",", ":"),
                                         allow_nan=False).encode("utf-8")),
        "q_semantics": "current logical filtered xyzw captures; no physical channel remap",
        "neutral_imu_semantics": "per-logical-sensor sign-invariant rotation mean over all neutral captures; xyzw",
        "fit_sample_policy": "three equally spaced captures per contact; neutral mean uses all neutral captures",
        "fit_contact_indices": {name: np.linspace(0, len(value) - 1, 3).astype(int).tolist()
                                for name, value in contacts.items()},
        "pca_policy": "all neutral/contact captures; uncentered anatomical left-relative rotation logs; trust clip((energy-.6)/.3,0,1); PCA controls hinge axes only, root swing transfer disabled",
        "pca_sample_count": len(quaternions),
        "native_pose": "current decoded installation mapper before anatomical projection/planarization; existing world root copied exactly",
        "fixed_parameter_count": 30, "shape_optimized": False,
        "fit_used_repeat": False, "independent_repeat_validated": False,
        "runtime_gesture_selection_for_source": False,
        "physical_accuracy_claimed": False,
        "validation": "Captured holds only; no independent repeat, blind, cross-user, or physical accuracy validation.",
        "neutral_boundary": "Measured installation-open input maps to the declared installation pose_0 label; root-stage base is never the target.",
        "neutral_target_policy": "installation-label-pose0-v1"}
    SensorMotionRefit(profile, side)
    result = copy.deepcopy(contact_payload)
    result["sensor_motion_refit"] = profile
    result["motion_refit_samples"] = samples
    json.dumps(result, allow_nan=False)
    return result


def verify_return_open(installation, contact_payload, side, hardware_id, return_open_xyzw):
    """Validate a held-out open capture without fitting or recentering.

    Per-joint input/output angular limits are explicit model-space engineering
    budgets. The caller supplies a fresh static sequence after fist release.
    """
    result = copy.deepcopy(contact_payload)
    profile = result.get('sensor_motion_refit', {})
    if profile.get('calibration_policy') != CALIBRATION_POLICY:
        raise ValueError('Compute the current wearing calibration before return-open validation')
    samples = _capture_array(return_open_xyzw, 'return-open', 30)
    cal = Raw2MANOCalibratorNumPy.decode(copy.deepcopy(installation),
        expected_side=MoCapHandIDEnum(side), expected_hardware_id=hardware_id)
    if profile.get('source_dependency') != cal.dependency_token:
        raise ValueError('Return-open capture belongs to another installation')
    if result.get('depends_on') != cal.dependency_token:
        raise ValueError('Contact payload belongs to another installation')
    shape = array(result.get('params'), (10,), 'fixed shape')
    if np.any(shape != 0.):
        raise ValueError('Return-open verification requires the fixed zero shape')
    if not np.allclose(array(profile.get('basis'), (16, 3, 3), 'basis'),
                       cal._axislayer.TMPL_R_p_a, atol=1e-6, rtol=0):
        raise ValueError('Motion profile basis differs from current installation rig')
    validate_root_motion_quality(cal.quality_report)
    raw, _ = native_poses(cal, samples)
    target = neutral_target(cal, np.asarray(profile['basis']))
    saved_target = array(profile.get('neutral_target_pose'), (16, 3), 'neutral target')
    if not np.allclose(saved_target, target, atol=1e-10, rtol=0):
        raise ValueError('Neutral target differs from the declared installation label')
    model = HandNumpy(side)
    tangents = root_tangent_axes_from_joints(model.forward(np.zeros((16, 3)), shape).joints)
    runtime = SensorMotionRefit(profile, side, root_tangent_axes=tangents)
    output = runtime.apply_batch(raw)
    neutral = np.asarray(profile['neutral_input_pose'])
    input_error = np.degrees((R.from_rotvec(raw[:, 1:].reshape(-1, 3)) *
        R.from_rotvec(np.tile(neutral[1:], (len(raw), 1))).inv()).magnitude()).reshape(len(raw), 15)
    output_error = np.degrees((R.from_rotvec(output[:, 1:].reshape(-1, 3)) *
        R.from_rotvec(np.tile(target[1:], (len(raw), 1))).inv()).magnitude()).reshape(len(raw), 15)
    input_p95, output_p95 = np.percentile(input_error, 95, axis=0), np.percentile(output_error, 95, axis=0)
    input_median, output_median = np.median(input_error, axis=0), np.median(output_error, axis=0)
    root_ids = CHAINS[:, 0]
    normal = np.asarray(profile['basis'])[root_ids, :, 1].copy()
    normal -= np.sum(normal * tangents, axis=1)[:, None] * tangents
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    frames = np.stack([tangents, normal, np.cross(tangents, normal)], axis=-1)
    actual = R.from_rotvec(output[:, root_ids].reshape(-1, 3)).as_matrix().reshape(-1, 5, 3, 3) @ frames
    expected = R.from_rotvec(target[root_ids]).as_matrix() @ frames
    axes_error = np.degrees(np.arccos(np.clip(np.sum(actual * expected, axis=-2), -1., 1.)))
    report = dict(passed=False, count=len(samples), limit_deg=RETURN_OPEN_LIMIT_DEG,
        input_limit_deg=RETURN_OPEN_INPUT_LIMIT_DEG, output_limit_deg=RETURN_OPEN_LIMIT_DEG,
        input_joint_p95_deg=input_p95.tolist(), output_joint_p95_deg=output_p95.tolist(),
        input_joint_median_deg=input_median.tolist(), output_joint_median_deg=output_median.tolist(),
        decision_statistic='per-joint median across captured frames',
        output_root_tangent_normal_out_p95_deg=np.percentile(axes_error, 95, axis=0).tolist(),
        output_root_tangent_normal_out_median_deg=np.median(axes_error, axis=0).tolist(),
        policy='held-out-return-open-v3', used_for_fit=False,
        threshold_basis='engineering model-space budget, not physical accuracy certification')
    for label, errors, limit in [('input reference', input_median, RETURN_OPEN_INPUT_LIMIT_DEG),
                                  ('corrected output', output_median, RETURN_OPEN_LIMIT_DEG)]:
        bad = np.flatnonzero(errors > limit)
        if bad.size:
            detail = ', '.join(f'{joint_description(i+1)} (joint_{i+1}): {errors[i]:.1f} deg' for i in bad)
            named = '；'.join(f'{joint_description(i+1, True)} {errors[i]:.1f}°' for i in bad)
            if label == 'input reference':
                en = ('First retry Return-Open Verification in the same installation hand/wrist pose. '
                      'If it persists, recapture Installation - Open Hand and recompute installation, '
                      'then redo all four contacts, fist, and return-open validation.')
                zh = (f'返回平展输入与原参考相差过大（中位数容差{limit:g}°）：{named}。\n'
                      '先恢复安装标定时相同的手型和手腕朝向，手动重试“返回平展验证”。\n'
                      '仍失败：重采“安装-平展”并重新计算安装，然后重做四次对指、握拳和返回平展。')
                steps = ('installation_open', 'installation_compute', 'contact_index', 'contact_middle',
                         'contact_ring', 'contact_little', 'contact_compute', 'fist_capture', 'verify_open')
            else:
                fingers = [name for name, chain in zip(NAMES, CHAINS) if any(j in bad+1 for j in chain)]
                affected = list(NAMES[:4]) if 'thumb' in fingers else fingers
                retake = [name for name in NAMES[:4] if name in affected]
                contact_name = {'index':'食指','middle':'中指','ring':'无名指','little':'小指'}[retake[0]]
                en = ('Input reference is within tolerance, but corrected output is not. '
                      'Retry the same open pose once; if persistent, start at Thumb to '
                      + ', '.join(retake) + ' and recompute using the other retained captures. '
                      'If the installation-open pose was wrong, redo installation and all later steps instead.')
                zh = (f'平展校正后的手型超差（中位数上限{limit:g}°）：{named}。\n'
                      '输入参考在容差内，先保持同一平展姿势手动重试一次。\n'
                       f'仍失败：只重采受影响的对指（{contact_name}等），保留其他采样并重新计算，再返回平展验证。'
                      '若最初安装平展姿势不正确，应从“安装-平展”重做所有后续步骤。')
                steps = tuple('contact_'+name for name in retake) + ('contact_compute', 'verify_open')
            raise CalibrationGuidanceError(f'Return-open {label} rejected (median: {detail}). {en}', zh, steps)
    report['passed'] = True
    report['input_reference_warning_joint_ids'] = (np.flatnonzero(input_median > 30.) + 1).tolist()
    result['sensor_motion_refit']['quality']['return_open_validation'] = report
    result.setdefault('motion_refit_samples', {})['return_open_xyzw'] = samples.tolist()
    return result
