"""Contact-constraint calibration stages, split out of calibration.py.

Moved out of ``algorithm.hand.calibration`` so that PyArmor's per-file size
limit is not exceeded; ``calibration.py`` re-exports every name below, so
existing ``from algorithm.hand.calibration import ...`` call sites are
unchanged.  Contains no references back into ``calibration.py``.
"""
import torch
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF
from typing import Any
from scipy.spatial.transform import Rotation as R
from manotorch.manolayer import ManoLayer

from common.enums import MoCapHandIDEnum
from algorithm.hand.safety import (
    FINGER_JOINT_IDS,
    PoseProjectionReport,
    apply_flexion_offset,
    planarize_four_fingers,
    planarize_index_lateral,
    project_anatomical_rotvec,
)
from common.version import (
    ANATOMICAL_FRAME_VERSION,
    CALIBRATION_SCHEMA_VERSION,
    IMU_MAPPING_VERSION,
    HAND_MODEL_VERSION,
    PROJECT_VERSION,
)
from common.resources import hand_assets_dir

class ContactConstraintCalibrator:
    """Make a measured thumb/fingertip contact coincide in the MANO model.

    The glove IMUs measure orientation, not position.  A capture made while
    two real fingertips are touching therefore supplies the missing positional
    constraint: at that pose the corresponding MANO tips must have the same
    position. We solve a small, bounded correction shared by the approaching
    finger and thumb. At runtime their weights are driven independently by
    their own IMUs, so closing another finger cannot move a stationary thumb.
    """

    VERSION = 5
    MAX_CORRECTION_DEG = 35.0
    # A real repeat contact rarely reproduces the captured IMU pose within the
    # old 15-degree cutoff.  Keep full assistance near the anchor, then fade it
    # smoothly over a wider neighbourhood instead of switching off too early.
    FULL_WEIGHT_DEG = 8.0
    ZERO_WEIGHT_DEG = 30.0
    MAX_WEIGHT_STEP = 0.12
    # 拇指的"最近锚点"用硬 argmin 选取，当拇指悬停在两指之间、或 IMU 噪声让
    # 距离排序来回翻转时，配对修正会在两个相差可达 ~120° 的方向之间来回切换，
    # 表现为对指时/对指后拇指突跳一下。这里给"拇指归属锚点"加死区：只有当另一
    # 个锚点比当前归属锚点近超过该角度时才切换，避免来回翻转。
    # 死区必须小于小指/无名指拇指锚点之间的实际夹角(~5.2°)：这两根手指的拇指
    # 姿态本就接近，若死区 ≥ 该夹角，对指小指时拇指会永久卡在"无名指"归属上，
    # 拇指被修正到无名指方向，小指对指残留 ~8mm 间隙。2° 仍远大于拇指 IMU 噪声
    # (~1°)，不会重新带回拇指突跳，同时允许小指↔无名指正确切换。
    THUMB_OWNER_HYSTERESIS_DEG = 2.0
    THUMB_TIP_ID = 4
    CONTACT_SPECS = {
        "index": {"pose_joint_ids": (1, 2, 3), "tip_id": 8},
        "middle": {"pose_joint_ids": (4, 5, 6), "tip_id": 12},
        "little": {"pose_joint_ids": (7, 8, 9), "tip_id": 20},
        "ring": {"pose_joint_ids": (10, 11, 12), "tip_id": 16},
    }
    THUMB_POSE_JOINT_IDS = (13, 14, 15)
    # 四指的 IMU 安装误差均超出全局 full/zero 阈值能覆盖的范围(食/中指约
    # 10~36°、无名指约 30°、小指约 42~51°)，使对指/握拳姿态不易复现到标定锚点
    # 附近、修正易过早淡出。这里为四指各自放宽激活窗口：小指误差最大、放宽最多，
    # 无名指次之；食/中指误差最小、放宽到与无名指一致，使四指握拳/对指效果一致。
    PER_FINGER_FULL_WEIGHT_DEG = {"index": 13.0, "middle": 13.0,
                                  "little": 14.0, "ring": 13.0}
    PER_FINGER_ZERO_WEIGHT_DEG = {"index": 48.0, "middle": 48.0,
                                  "little": 55.0, "ring": 48.0}
    # 四指接触修正上界统一放宽到 45°：指尖离拇指较远、安装误差较大，左手的
    # "little" 修正已接近全局 35° 上限，需要更多余量才不会被 clamp 到无法收敛
    # 对指姿态；食/中/无名指误差次之，同样放宽以免在部分手上被 35° 上限截断、
    # 留下任务空间精修器无法跨越的残余间隙。
    PER_FINGER_MAX_CORRECTION_DEG = {"index": 45.0, "middle": 45.0,
                                     "little": 45.0, "ring": 45.0}
    # 小指的 IMU 安装误差远大于其余手指(约 42~51°)，映射后的 MANO 姿态噪声也
    # 最大，对指过程中指尖高频抖动明显。对其姿态做 One-Euro 自适应低通以压低
    # 抖动：静止(持握)时按 tau 强平滑、运动(接近)时按速度自适应放宽截止频率以
    # 减小滞后，从而在去抖的同时保住对指精度。低通收敛到真实姿态，稳态精度不变。
    # tau 为静止时间常数(秒)，0 表示不平滑。其余手指沿用全局默认(POSE_SMOOTH_TAU_S)。
    POSE_SMOOTH_TAU_S = 0.0
    PER_FINGER_POSE_SMOOTH_TAU_S = {"little": 0.10}
    # One-Euro 自适应低通参数：beta 控制速度对截止频率的提升幅度，d_cutoff 是
    # 速度本身的低通截止频率(Hz)。静止时截止频率≈min_cutoff(强平滑、不抖)，
    # 运动时随速度升高(小滞后、保精度)，从而同时兼顾不抖动与对指精度。
    POSE_SMOOTH_BETA = 5.0
    POSE_SMOOTH_D_CUTOFF_HZ = 3.0
    # 接触修正权重每帧最大变化量。旧全局 0.04 在快速对指时约需 25 帧(≈0.4s)才
    # 从 0 淡入到 1，正是用户感觉到的"对指惯性"之一。粗修正已由任务空间精修器
    # (FingertipContactRefiner)兜底贴指并低通掉残余抖动，粗修正本身只需平滑、
    # 稳定、够快、不再承担精度，故全局提到 0.12、小指(安装误差/修正最大)提到
    # 0.15。若加快后指尖重新出现高频抖动，优先回调 FingertipContactRefiner 的
    # DQ_ALPHA，而不是先降这里的步长。
    PER_FINGER_MAX_WEIGHT_STEP = {"little": 0.15}

    @classmethod
    def _max_correction_deg(cls, name: str) -> float:
        return float(cls.PER_FINGER_MAX_CORRECTION_DEG.get(
            name, cls.MAX_CORRECTION_DEG))

    def _max_weight_step_for(self, name: str) -> float:
        """Per-frame weight-slew cap for a finger's correction weight."""
        return float(self.PER_FINGER_MAX_WEIGHT_STEP.get(
            name, self.max_weight_step))

    def __init__(
        self,
        anchors: dict[str, torch.Tensor | np.ndarray | list],
        corrections: dict[str, torch.Tensor | np.ndarray | list],
        hand_category: str = "right",
        quality_report: dict[str, Any] | None = None,
        full_weight_deg: float = FULL_WEIGHT_DEG,
        zero_weight_deg: float = ZERO_WEIGHT_DEG,
        max_weight_step: float = MAX_WEIGHT_STEP,
    ):
        side = hand_category.value if isinstance(hand_category, MoCapHandIDEnum) else str(hand_category)
        if side not in ("left", "right"):
            raise ValueError(f"invalid MANO hand side: {side!r}")
        if not 0.0 <= float(full_weight_deg) < float(zero_weight_deg):
            raise ValueError("contact activation thresholds must satisfy 0 <= full < zero")
        if not 0.0 < float(max_weight_step) <= 1.0:
            raise ValueError("contact max_weight_step must be in (0, 1]")
        if not anchors or set(anchors) != set(corrections):
            raise ValueError("contact anchors and corrections must have the same non-empty keys")

        self.hand_category = side
        self.full_weight_deg = float(full_weight_deg)
        self.zero_weight_deg = float(zero_weight_deg)
        self.max_weight_step = float(max_weight_step)
        self.anchors: dict[str, torch.Tensor] = {}
        self.corrections: dict[str, torch.Tensor] = {}
        for name in anchors:
            if name not in self.CONTACT_SPECS:
                raise ValueError(f"unknown fingertip contact: {name!r}")
            anchor = torch.as_tensor(anchors[name], dtype=torch.float32).detach().cpu()
            correction = torch.as_tensor(corrections[name], dtype=torch.float32).detach().cpu()
            if anchor.shape != (16, 3) or correction.shape != (16, 3):
                raise ValueError(f"contact {name!r} must contain (16, 3) poses")
            if not bool(torch.isfinite(anchor).all() and torch.isfinite(correction).all()):
                raise ValueError(f"contact {name!r} contains non-finite values")
            max_deg = float(torch.rad2deg(torch.linalg.norm(correction, dim=1)).max())
            cap_deg = self._max_correction_deg(name)
            if max_deg > cap_deg + 1e-3:
                raise ValueError(
                    f"contact {name!r} correction {max_deg:.1f}° exceeds "
                    f"{cap_deg:.1f}°")
            self.anchors[name] = anchor.clone()
            self.corrections[name] = correction.clone()
        self.quality_report = dict(quality_report or {})
        self._runtime_cache: dict[tuple[str, torch.dtype], tuple[dict, dict]] = {}
        self._smoothed_weights: dict[str, float] | None = None
        self._smoothed_thumb_weights: dict[str, float] | None = None
        # 拇指归属锚点的带死区状态，用于抑制对指时/对指后的偶发突跳。
        self._thumb_owner: str | None = None
        # 高噪声手指(小指)姿态的一阶低通状态与上一帧时间戳，用于对指过程抗抖。
        self._smoothed_finger_poses: dict[str, torch.Tensor] = {}
        self._smoothed_finger_velocities: dict[str, torch.Tensor] = {}
        self._last_pose_timestamp_s: float | None = None

    @staticmethod
    def _axis_angle_to_quaternion(rotvec: torch.Tensor) -> torch.Tensor:
        """Differentiable axis-angle to xyzw quaternion conversion."""
        angle = torch.linalg.norm(rotvec, dim=-1, keepdim=True)
        half = 0.5 * angle
        small = angle < 1e-7
        scale = torch.where(
            small,
            0.5 - angle.square() / 48.0,
            torch.sin(half) / torch.clamp(angle, min=1e-7),
        )
        return torch.cat((rotvec * scale, torch.cos(half)), dim=-1)

    @classmethod
    def _pose_distance_deg(
        cls, pose: torch.Tensor, anchor: torch.Tensor, joint_ids: tuple[int, ...]
    ) -> torch.Tensor:
        current_q = cls._axis_angle_to_quaternion(pose[list(joint_ids)])
        anchor_q = cls._axis_angle_to_quaternion(anchor[list(joint_ids)])
        dots = torch.sum(current_q * anchor_q, dim=-1).abs().clamp(0.0, 1.0)
        angles = 2.0 * torch.acos(dots)
        return torch.rad2deg(torch.sqrt(torch.mean(angles.square())))

    def _activation_window(self, name: str) -> tuple[float, float]:
        full = float(self.PER_FINGER_FULL_WEIGHT_DEG.get(
            name, self.full_weight_deg))
        zero = float(self.PER_FINGER_ZERO_WEIGHT_DEG.get(
            name, self.zero_weight_deg))
        return full, zero

    def _activation_weight(self, distance_deg: float,
                           name: str | None = None) -> float:
        full, zero = self._activation_window(name) if name else (
            self.full_weight_deg, self.zero_weight_deg)
        if distance_deg <= full:
            return 1.0
        if distance_deg >= zero:
            return 0.0
        x = (zero - distance_deg) / (zero - full)
        return float(x * x * (3.0 - 2.0 * x))

    def _select_thumb_owner(self, thumb_distances: dict[str, float]) -> str:
        """Pick the thumb-owning anchor with a deadband.

        ``min(thumb_distances)`` is a hard argmin; when the thumb hovers
        between two anchors (or IMU noise flips the ordering) the paired thumb
        correction toggles between anchors whose corrections differ by >100°,
        jerking the thumb.  Keep the current owner until another anchor is
        clearly (by ``THUMB_OWNER_HYSTERESIS_DEG``) closer.
        """
        candidate = min(thumb_distances, key=thumb_distances.get)
        owner = self._thumb_owner
        if owner is not None:
            owner_dist = thumb_distances.get(owner)
            if (owner_dist is not None and candidate != owner
                    and thumb_distances[candidate]
                    >= owner_dist - self.THUMB_OWNER_HYSTERESIS_DEG):
                return owner
        self._thumb_owner = candidate
        return candidate

    def _pose_smoothing_dt(self, timestamp_s: float | None) -> float:
        """Frame delta for the per-finger pose low-pass.

        The live path supplies the IMU timestamp so the smoothing is
        frame-rate independent; offline callers (no timestamp) fall back to a
        nominal 60 Hz step.
        """
        if timestamp_s is None:
            return 1.0 / 60.0
        ts = float(timestamp_s)
        if self._last_pose_timestamp_s is None:
            self._last_pose_timestamp_s = ts
            return 1.0 / 60.0
        dt = max(ts - self._last_pose_timestamp_s, 1e-6)
        self._last_pose_timestamp_s = ts
        return dt

    @staticmethod
    def _one_euro_smoothing(dt: float,
                            cutoff: float | torch.Tensor) -> float | torch.Tensor:
        """Smoothing factor of a first-order low-pass at ``cutoff`` Hz."""
        r = 2.0 * np.pi * cutoff * dt
        return r / (r + 1.0)

    def _smooth_finger_pose(self, pose: torch.Tensor,
                            timestamp_s: float | None) -> torch.Tensor:
        """One-Euro adaptive low-pass of fingers flagged for anti-jitter smoothing.

        The cutoff rises with filtered velocity: a moving finger tracks its
        target closely (small lag -> precision) while a stationary finger is
        smoothed hard (jitter suppressed).  The low-pass converges to the true
        pose, so steady-state precision is unchanged.
        """
        if not self.PER_FINGER_POSE_SMOOTH_TAU_S:
            return pose
        dt = self._pose_smoothing_dt(timestamp_s)
        out = pose.clone()
        alpha_d = float(self._one_euro_smoothing(dt, self.POSE_SMOOTH_D_CUTOFF_HZ))
        for name, tau in self.PER_FINGER_POSE_SMOOTH_TAU_S.items():
            if tau <= 0.0 or name not in self.CONTACT_SPECS:
                continue
            ids = self.CONTACT_SPECS[name]["pose_joint_ids"]
            current = out[list(ids)]
            prev = self._smoothed_finger_poses.get(name)
            if prev is None:
                self._smoothed_finger_poses[name] = current.detach().cpu().clone()
                self._smoothed_finger_velocities[name] = torch.zeros_like(
                    current.detach().cpu())
                continue
            prev = prev.to(device=current.device, dtype=current.dtype)
            vel_hat = self._smoothed_finger_velocities[name].to(
                device=current.device, dtype=current.dtype)
            velocity = (current - prev) / dt
            vel_hat = alpha_d * velocity + (1.0 - alpha_d) * vel_hat
            min_cutoff = 1.0 / (2.0 * np.pi * tau)
            cutoff = min_cutoff + self.POSE_SMOOTH_BETA * torch.abs(vel_hat)
            alpha = self._one_euro_smoothing(dt, cutoff)
            smoothed = prev + alpha * (current - prev)
            self._smoothed_finger_poses[name] = smoothed.detach().cpu().clone()
            self._smoothed_finger_velocities[name] = vel_hat.detach().cpu().clone()
            out[list(ids)] = smoothed
        return out

    def apply(self, pose: torch.Tensor,
              timestamp_s: float | None = None) -> tuple[torch.Tensor, dict[str, Any]]:
        """Apply at most one contact correction to a mapped MANO pose."""
        if tuple(pose.shape) != (16, 3) or not bool(torch.isfinite(pose).all()):
            raise ValueError(f"MANO pose must be a finite (16, 3) tensor, got {tuple(pose.shape)}")
        pose = self._smooth_finger_pose(pose, timestamp_s)

        cache_key = (str(pose.device), pose.dtype)
        cached = self._runtime_cache.get(cache_key)
        if cached is None:
            cached = (
                {name: value.to(device=pose.device, dtype=pose.dtype)
                 for name, value in self.anchors.items()},
                {name: value.to(device=pose.device, dtype=pose.dtype)
                 for name, value in self.corrections.items()},
            )
            self._runtime_cache[cache_key] = cached
        runtime_anchors, runtime_corrections = cached
        names = tuple(runtime_anchors)
        distance_tensors = []
        thumb_distance_tensors = []
        for name in names:
            # Each target finger is detected from its own three IMUs.  Thumb
            # pose is deliberately excluded so several fingers can remain in
            # contact with one shared thumb without forcing a winner switch.
            joint_ids = self.CONTACT_SPECS[name]["pose_joint_ids"]
            distance_tensors.append(
                self._pose_distance_deg(pose, runtime_anchors[name], joint_ids))
            thumb_distance_tensors.append(self._pose_distance_deg(
                pose, runtime_anchors[name], self.THUMB_POSE_JOINT_IDS))
        # One device synchronization per frame, irrespective of anchor count.
        distance_values = torch.stack(distance_tensors).detach().cpu().tolist()
        distances = dict(zip(names, (float(value) for value in distance_values)))
        thumb_distance_values = torch.stack(
            thumb_distance_tensors).detach().cpu().tolist()
        thumb_distances = dict(zip(
            names, (float(value) for value in thumb_distance_values)))
        nearest = min(distances, key=distances.get)
        target_weights = {
            name: self._activation_weight(distances[name], name)
            for name in names}
        nearest_thumb = self._select_thumb_owner(thumb_distances)
        # Only the closest thumb anchor owns the thumb at a time. Averaging
        # several active thumb corrections breaks the exact paired solution
        # even when target and thumb are both precisely at a captured contact.
        # The per-frame weight slew below still cross-fades anchor switches.
        target_thumb_weights = {
            name: (self._activation_weight(thumb_distances[name], name)
                   if name == nearest_thumb else 0.0)
            for name in names
        }
        if self._smoothed_weights is None:
            self._smoothed_weights = dict(target_weights)
            self._smoothed_thumb_weights = dict(target_thumb_weights)
        else:
            for name, target in target_weights.items():
                current = self._smoothed_weights.get(name, 0.0)
                step = self._max_weight_step_for(name)
                change = float(np.clip(target - current, -step, step))
                self._smoothed_weights[name] = float(np.clip(current + change, 0.0, 1.0))
            for name, target in target_thumb_weights.items():
                current = self._smoothed_thumb_weights.get(name, 0.0)
                change = float(np.clip(
                    target - current, -self.max_weight_step, self.max_weight_step))
                self._smoothed_thumb_weights[name] = float(
                    np.clip(current + change, 0.0, 1.0))

        corrected = pose.clone()
        # Target chains respond only to their own IMUs.
        for name in names:
            weight = self._smoothed_weights[name]
            if weight <= 0.0:
                continue
            target_ids = self.CONTACT_SPECS[name]["pose_joint_ids"]
            corrected[list(target_ids)] += runtime_corrections[name][list(target_ids)] * weight

        # Thumb correction responds only to the thumb's three IMUs. It can
        # therefore compensate its dorsal sensor/skin offset without changing
        # when an independently moving finger approaches it.
        # 拇指修正按激活权重 *缩放*，而不是除以总权重归一化。归一化会抵消掉
        # 激活权重：当只有一个归属锚点时除数恰等于该权重，于是权重一旦从 0 变成
        # 非零，整个修正(可达 MAX_CORRECTION_DEG)就在这一帧一次性加上——拇指在
        # 跨过激活窗口(例如从握拳中伸出)的瞬间突跳一下，即用户看到的"卡一下"。
        # 改为直接累加加权修正，让 max_weight_step 的每帧限速真正起到淡入/淡出
        # 作用；锚点切换时两根锚点的加权修正自然交叉淡化，无需归一化。
        thumb_delta = torch.zeros_like(
            corrected[list(self.THUMB_POSE_JOINT_IDS)])
        for name in names:
            weight = self._smoothed_thumb_weights[name]
            if weight <= 0.0:
                continue
            thumb_delta += (
                runtime_corrections[name][list(self.THUMB_POSE_JOINT_IDS)]
                * weight)
        corrected[list(self.THUMB_POSE_JOINT_IDS)] += thumb_delta
        active_contacts = tuple(
            name for name in names if self._smoothed_weights[name] > 1e-3)
        strongest = max(names, key=lambda name: self._smoothed_weights[name])
        strongest_weight = self._smoothed_weights[strongest]
        return corrected, {
            "active_contact": strongest if strongest_weight > 1e-3 else None,
            "active_contacts": active_contacts,
            "nearest_contact": nearest,
            "weight": strongest_weight,
            "weights": dict(self._smoothed_weights),
            "thumb_weights": dict(self._smoothed_thumb_weights),
            "similarity_deg": distances[strongest],
            "thumb_similarity_deg": thumb_distances[
                nearest_thumb],
        }

    @classmethod
    def fit(
        cls,
        contact_poses: dict[str, torch.Tensor | np.ndarray | list],
        hand_category: str = "right",
        shape_params: torch.Tensor | np.ndarray | list | None = None,
        iter_num: int = 300,
        compute_device: torch.device | str | None = None,
    ) -> "ContactConstraintCalibrator":
        """Solve bounded additive joint corrections for known contact poses."""
        if not contact_poses:
            raise ValueError("at least one contact pose is required")
        if iter_num <= 0:
            raise ValueError("iter_num must be positive")
        side = hand_category.value if isinstance(hand_category, MoCapHandIDEnum) else str(hand_category)
        device = torch.device(compute_device or "cpu")
        shape = torch.zeros(10, dtype=torch.float32, device=device) if shape_params is None else \
            torch.as_tensor(shape_params, dtype=torch.float32, device=device)
        if shape.shape != (10,) or not bool(torch.isfinite(shape).all()):
            raise ValueError("shape_params must be a finite (10,) tensor")
        mano_layer = ManoLayer(
            rot_mode="axisang", use_pca=False, side=side, center_idx=None,
            flat_hand_mean=True,
            mano_assets_root=str(hand_assets_dir())).to(device)

        anchors: dict[str, torch.Tensor] = {}
        corrections: dict[str, torch.Tensor] = {}
        quality: dict[str, Any] = {}
        for name, value in contact_poses.items():
            if name not in cls.CONTACT_SPECS:
                raise ValueError(f"unknown fingertip contact: {name!r}")
            max_rad = float(np.radians(cls._max_correction_deg(name)))
            anchor = torch.as_tensor(value, dtype=torch.float32, device=device).detach()
            if anchor.shape != (16, 3) or not bool(torch.isfinite(anchor).all()):
                raise ValueError(f"contact {name!r} must be a finite (16, 3) pose")
            # Share the bounded correction across both measured chains. Their
            # runtime activations remain independent (see apply()).
            selected = (
                cls.CONTACT_SPECS[name]["pose_joint_ids"]
                + cls.THUMB_POSE_JOINT_IDS)
            selected_tensor = torch.tensor(selected, dtype=torch.long, device=device)
            delta = torch.zeros_like(anchor, requires_grad=True)
            optimizer = torch.optim.Adam([delta], lr=0.03)
            target_tip_id = cls.CONTACT_SPECS[name]["tip_id"]

            with torch.no_grad():
                before_output = mano_layer(anchor.reshape(1, 48), shape.reshape(1, 10))
                before_mm = float(torch.linalg.norm(
                    before_output.joints[0, cls.THUMB_TIP_ID]
                    - before_output.joints[0, target_tip_id]) * 1000.0)

            for _ in range(int(iter_num)):
                optimizer.zero_grad()
                candidate = anchor + delta
                output = mano_layer(candidate.reshape(1, 48), shape.reshape(1, 10))
                separation = (output.joints[0, cls.THUMB_TIP_ID]
                              - output.joints[0, target_tip_id])
                # Metre-squared contact loss.  The very small prior selects a
                # gentle solution without overpowering a 10-20 mm residual.
                loss = torch.sum(separation.square()) + 1e-7 * torch.mean(delta.square())
                loss.backward()
                optimizer.step()
                with torch.no_grad():
                    keep = torch.zeros(16, dtype=torch.bool, device=device)
                    keep[selected_tensor] = True
                    # Boolean advanced indexing returns a copy; zero_() on it
                    # does not modify delta and previously let one contact
                    # correction warp every unrelated finger.
                    delta[~keep] = 0.0
                    selected_delta = delta[selected_tensor]
                    norms = torch.linalg.norm(selected_delta, dim=1, keepdim=True)
                    scale = torch.clamp(max_rad / torch.clamp(norms, min=1e-8), max=1.0)
                    delta[selected_tensor] = selected_delta * scale

            correction = delta.detach()
            with torch.no_grad():
                after_output = mano_layer(
                    (anchor + correction).reshape(1, 48), shape.reshape(1, 10))
                after_mm = float(torch.linalg.norm(
                    after_output.joints[0, cls.THUMB_TIP_ID]
                    - after_output.joints[0, target_tip_id]) * 1000.0)
                correction_deg = torch.rad2deg(torch.linalg.norm(correction, dim=1))
            anchors[name] = anchor.cpu()
            corrections[name] = correction.cpu()
            quality[name] = {
                "before_gap_mm": before_mm,
                "after_gap_mm": after_mm,
                "max_correction_deg": float(correction_deg.max().cpu()),
                "mean_correction_deg": float(correction_deg[selected_tensor].mean().cpu()),
            }

        return cls(
            anchors=anchors,
            corrections=corrections,
            hand_category=side,
            quality_report=quality,
        )

    def encode(self) -> dict[str, Any]:
        return {
            "version": self.VERSION,
            "hand_category": self.hand_category,
            "full_weight_deg": self.full_weight_deg,
            "zero_weight_deg": self.zero_weight_deg,
            "max_weight_step": self.max_weight_step,
            "anchors": {name: value.tolist() for name, value in self.anchors.items()},
            "corrections": {name: value.tolist() for name, value in self.corrections.items()},
            "quality_report": self.quality_report,
        }

    @classmethod
    def decode(
        cls,
        data: dict[str, Any],
        shape_params: torch.Tensor | np.ndarray | list | None = None,
    ) -> "ContactConstraintCalibrator":
        if not isinstance(data, dict):
            raise ValueError("incompatible contact-constraint calibration")
        version = data.get("version")
        if version in (1, 2, 3, 4):
            # Refit old payloads into v5's bounded split correction. Runtime
            # target/thumb activation is independent, so no physical recapture
            # is required and other fingers can no longer drag the thumb.
            migrated = cls.fit(
                contact_poses=data.get("anchors", {}),
                hand_category=data.get("hand_category", "right"),
                shape_params=(torch.zeros(10) if shape_params is None
                              else shape_params),
                iter_num=300,
            )
            old_quality = data.get("quality_report") or {}
            for name, report in migrated.quality_report.items():
                capture = old_quality.get(name, {}).get("capture")
                if capture is not None:
                    report["capture"] = capture
            return migrated
        if version != cls.VERSION:
            raise ValueError("incompatible contact-constraint calibration")
        return cls(
            anchors=data.get("anchors", {}),
            corrections=data.get("corrections", {}),
            hand_category=data.get("hand_category", "right"),
            quality_report=data.get("quality_report"),
            full_weight_deg=data.get("full_weight_deg", cls.FULL_WEIGHT_DEG),
            zero_weight_deg=data.get("zero_weight_deg", cls.ZERO_WEIGHT_DEG),
            max_weight_step=data.get("max_weight_step", cls.MAX_WEIGHT_STEP),
        )


class GPRInstallationCalibrator:
    def __init__(self, train_pose, label_pose):
        assert train_pose.shape == label_pose.shape, "The shape of train_pose and label_pose must be the same"
        assert train_pose.shape[1] == 16, "The second dimension of train_pose and label_pose must be 16 (16 joints)"
        assert train_pose.shape[2] == 3, "The third dimension of train_pose and label_pose must be 3 (rotvec)"

        self._train_pose = train_pose
        self._label_pose = label_pose

        self.gprs = [self._build_gpr([idx]) for idx in range(16)]

    def _build_gpr(self, idx: list[int]):
        kernel = ConstantKernel(constant_value=1.0) * RBF(length_scale=1.0)  # 常数核与RBF核的乘积
        gpr = GaussianProcessRegressor(kernel=kernel)  # 使用核函数和噪声方差创建高斯过程回归器
        train_pose = self._train_pose[:, idx, :]
        target_pose = self._label_pose[:, idx, :]

        gpr.fit(train_pose.reshape(train_pose.shape[0], -1), target_pose.reshape(target_pose.shape[0], -1))  # 用训练数据拟合模型
        return gpr

    def get_mano_param(self, mano_params: torch.Tensor) -> torch.Tensor:
        assert mano_params.shape == (16, 3), "The shape of mano_params must be (16, 3)"
        mano_params_np = mano_params.cpu().numpy()
        res = mano_params_np.copy()
        for idx, gpr in enumerate(self.gprs):
            res[idx] = gpr.predict(mano_params_np[idx, :].reshape(1, -1)).reshape(-1, 3)

        return torch.from_numpy(res).to(mano_params.device)


def get_vr_rotation(pose_1: R, pose_2: R ) -> R:
    """
     :param pose_1: 姿态1的四元数，形状为 (4,)
     :param pose_2: 姿态2的四元数，形状为 (4,)
    """

    A_y = (pose_2 * pose_1.inv()).as_rotvec()
    A_y /= np.linalg.norm(A_y)
    A_z = np.array([0., 0., 1.])[np.newaxis, :].repeat(len(pose_1), 0)
    A_x = np.cross(A_y, A_z)

    align_matrix = np.stack([A_x[:,:,np.newaxis], A_y[:,:,np.newaxis], A_z[:,:,np.newaxis]], axis=2).squeeze()

    return R.from_matrix(align_matrix)


class InstallationParams:
    rot_bias: np.ndarray
    rot_amp: np.ndarray

    def __init__(self):
        self.rot_bias = np.zeros((16, 3))
        self.rot_amp = np.ones((16,))


def point_match(src_pts: torch.Tensor, dst_pts: torch.Tensor) -> torch.Tensor:

    src_pts = src_pts.to(dst_pts.device)

    src_mean = torch.mean(src_pts, axis=0)
    dst_mean = torch.mean(dst_pts, axis=0)

    src_dc = src_pts - src_mean
    dst_dc = dst_pts - dst_mean

    w = src_dc.T @ dst_dc

    U, S, Vh = torch.linalg.svd(w, full_matrices=True)

    rot = Vh.T @ U.T
    t = dst_mean - rot @ src_mean

    src_pts = src_pts @ rot.T + t
    return src_pts

keypoints_verts_ids = torch.LongTensor([744, 708, 253,
                                        320, 295, 87, 144,
                                        444, 407, 365, 220,
                                        554, 518, 477, 290,
                                        672, 635, 589, 83,
                                        92, 78])


class FingertipContactRefiner:
    """Torch mirror of ``glove_lite.FingertipContactRefiner``.

    ``ContactConstraintCalibrator.apply`` is open-loop (a fixed per-anchor
    offset scaled by a noisy distance-derived weight).  This refiner runs a
    closed loop in task space on top of it: a hysteresis contact state gates a
    Jacobian-based joint adjustment that closes the *actual* fingertip-thumb
    gap, decoupling precision from pose offset and from the anti-jitter
    smoothing lag.  See the numpy class for the full rationale; the two must be
    kept in sync.
    """

    REFINE_FINGERS = ("index", "middle", "ring", "little")
    ENTER_GAP_M = 0.012      # gap below which the finger is "in contact"
    EXIT_GAP_M = 0.030       # gap above which it is clearly released (hysteresis)
    JACOBIAN_EPS = 1e-2      # finite-difference step (rad) for the tip Jacobian
    DAMP = 1e-6              # damped-least-squares regularizer on J J^T
    DQ_ALPHA = 0.30          # per-frame low-pass toward pinv@gap (jitter filter)
    MAX_DQ_MAG_RAD = 0.25    # hard safety clamp on the total task-space offset

    def __init__(self, mano_layer, contact_calibrator, shape):
        self._mano_layer = mano_layer
        self._shape = torch.as_tensor(shape, dtype=torch.float32).reshape(10)
        self._device = self._shape.device
        self._thumb_tip = int(contact_calibrator.THUMB_TIP_ID)
        self._pinv: dict[str, torch.Tensor] = {}
        self._ids: dict[str, tuple[int, ...]] = {}
        self._tip_ids: dict[str, int] = {}
        for name in self.REFINE_FINGERS:
            if name not in contact_calibrator.anchors:
                continue
            spec = contact_calibrator.CONTACT_SPECS[name]
            ids = tuple(int(j) for j in spec["pose_joint_ids"])
            tip_id = int(spec["tip_id"])
            # Linearise at the coarse-corrected contact pose (anchor+correction),
            # where the refiner actually operates — not the raw anchor.
            op_pose = torch.as_tensor(
                contact_calibrator.anchors[name], dtype=torch.float32,
                device=self._device).clone()
            op_pose += torch.as_tensor(
                contact_calibrator.corrections[name], dtype=torch.float32,
                device=self._device)
            jac = self._tip_jacobian(op_pose, ids, tip_id)
            self._pinv[name] = self._damped_pinv(jac)
            self._ids[name] = ids
            self._tip_ids[name] = tip_id
        self._in_contact = {name: False for name in self._pinv}
        self._dq: dict[str, torch.Tensor] = {
            name: torch.zeros((len(ids), 3), dtype=torch.float64)
            for name, ids in self._ids.items()
        }

    def _tip(self, pose: torch.Tensor, tip_id: int) -> torch.Tensor:
        with torch.no_grad():
            joints = self._mano_layer(
                pose.reshape(1, 48).to(self._device),
                self._shape.reshape(1, 10).to(self._device),
            ).joints
        return joints[0, tip_id].detach().cpu().double()

    def _tip_jacobian(self, anchor: torch.Tensor, ids: tuple[int, ...],
                      tip_id: int) -> torch.Tensor:
        base = self._tip(anchor, tip_id)
        jac = torch.zeros((3, 3 * len(ids)), dtype=torch.float64)
        col = 0
        for j in ids:
            for c in range(3):
                pert = anchor.detach().clone()
                pert[j, c] += self.JACOBIAN_EPS
                jac[:, col] = (self._tip(pert, tip_id) - base) / self.JACOBIAN_EPS
                col += 1
        return jac

    @staticmethod
    def _damped_pinv(jac: torch.Tensor) -> torch.Tensor:
        jjt = jac @ jac.T
        lam = FingertipContactRefiner.DAMP * (torch.trace(jjt) / 3.0)
        return jac.T @ torch.linalg.inv(
            jjt + lam * torch.eye(3, dtype=torch.float64))

    def refine(self, pose: torch.Tensor,
               joints: torch.Tensor) -> tuple[torch.Tensor, bool]:
        """Return ``(refined_pose, changed)``; ``joints`` is the FK of ``pose``."""
        if not self._pinv:
            return pose, False
        out = pose.detach().clone()
        thumb = joints[self._thumb_tip].detach().cpu().double()
        changed = False
        for name, pinv in self._pinv.items():
            ids = self._ids[name]
            gap = thumb - joints[self._tip_ids[name]].detach().cpu().double()
            dist = float(torch.linalg.norm(gap))
            if self._in_contact[name]:
                if dist > self.EXIT_GAP_M:
                    self._in_contact[name] = False
            elif dist < self.ENTER_GAP_M:
                self._in_contact[name] = True
            target = (pinv @ gap).reshape(len(ids), 3) if self._in_contact[name] \
                else torch.zeros((len(ids), 3), dtype=torch.float64)
            self._dq[name] = self._dq[name] + self.DQ_ALPHA * (target - self._dq[name])
            mag = float(torch.linalg.norm(self._dq[name]))
            if mag > self.MAX_DQ_MAG_RAD:
                self._dq[name] = self._dq[name] * (self.MAX_DQ_MAG_RAD / mag)
            if mag > 1e-9:
                out[list(ids)] = out[list(ids)] + self._dq[name].to(
                    device=out.device, dtype=out.dtype)
                changed = True
        return out, changed
