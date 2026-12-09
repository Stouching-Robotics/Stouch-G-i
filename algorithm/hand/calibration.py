import torch
import numpy as np
from loguru import logger
from typing import Any
from uuid import uuid4
from manotorch.axislayer import AxisLayerFK
from scipy.spatial.transform import Rotation as R
from manotorch.manolayer import ManoLayer, MANOOutput
from pydantic import BaseModel, model_validator, ConfigDict, field_serializer, field_validator

from common.datamodels import WristTrackerMsg
from common.calibration_root import ROOT_METHOD_FULL, ROOT_METHOD_SIMPLIFIED, solve_level_up_root
from common.calibration_limits import ROOT_AXIS_RESIDUAL_LIMIT_DEG, ROOT_POSE_ANGLE_WARN_OFF_DEG
from common.enums import MoCapHandIDEnum
from algorithm.utils import frame_mano_to_world, correct_mano_axis_mapping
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


class CalibrationQualityError(ValueError):
    """Raised when captured poses are complete but fail a quality gate."""

    def __init__(self, message, *, retry_steps=()):
        super().__init__(message)
        self.retry_steps = tuple(retry_steps)


# 当前向导约定：右手根部标定的 yaw 动作按“水平左转”采集（掌心相对、指尖朝内）。
# 该约定写入标定文件元数据 root_yaw_capture，运行时 decode 依此决定是否翻转 yaw
# 目标轴。旧文件无该字段 → 视为 "right"（旧流程右手也是右转），保持运行结果不变。
# 若今后向导改回右手右转，把这里改成 "right" 并重新标定即可（新老文件各自按元数据解释）。
RIGHT_YAW_CAPTURE_DIRECTION = "left"

# 左右手拇指逻辑统一开关（2026-09-17）。
#
# False（默认）= 右手与左手走**完全相同**的拇指映射路径：不做 180° 扭转翻转，
#                屈曲方向完全由安装标定解出的 local_installation_error 决定。
# True          = 恢复旧行为：右手拇指关节 13/14/15 额外做 180° 扭转翻转。
#
# 该开关只影响右手，左手在任何取值下行为都不变。仅用于真机 A/B 回归；
# 验证通过后应连同 _compute_rotvec_mano 里的分支一起删除。
# !!! 必须与 algorithm/lite/calibration.py 中的同名常量保持一致 !!!
APPLY_RIGHT_THUMB_TWIST_FLIP = False

# 每颗 IMU 独立世界系拟合开关（2026-09-18）。语义与 lite 侧同名常量完全一致。
#
# 背景：16 颗 BNO055 各自建立世界系，航向基准并不一致（实测中位 4~7°、
# 最大 8~14°，集中在拇指 13/14/15 与小指 8/9）。现行映射只用 imu_0 拟合出的
# 单一 V 给全部关节算全局安装误差，于是手腕旋转时偏差大的那几颗 IMU 会让
# 对应手指相对其他手指漂移——即"保持对指姿势转动/换角度看就错位"。
#
# False（默认）= 完全沿用现行映射，逐位不变。
# True          = 每颗 IMU 用自己拟合的 V_i（实测泄漏降 22~45%）。
# !!! 打开后必须重新标定，否则 local_installation_error 与新的 G 不配套 !!!
# !!! 必须与 algorithm/lite/calibration.py 中的同名常量保持一致 !!!
USE_PER_IMU_GLOBAL_FRAME = False


class WristPoseCalibrator:
    """
    使用 ICP 算法标定手腕姿态。
    """
    def __init__(
        self,
        hand_tracker_rot: R,
        hand_tracker_pos: np.ndarray,
        distal_pos_mano: np.ndarray,
        distal_pos_tracker: np.ndarray,
        max_rms_error_m: float = 0.015,
        quality_report: dict[str, Any] | None = None,
    ):
        if hand_tracker_pos.shape != (3,) or hand_tracker_rot.as_matrix().shape != (3, 3):
            raise ValueError("invalid wrist tracker root transform")
        if distal_pos_tracker.shape != (5, 3) or distal_pos_mano.shape != (5, 3):
            raise ValueError("wrist calibration requires five MANO and five tracker fingertip points")
        if np.any(~np.isfinite(hand_tracker_pos)) or np.any(~np.isfinite(distal_pos_tracker)):
            raise ValueError("wrist calibration contains non-finite points")
        # 用于保存目的
        self._hand_tracker_rot = hand_tracker_rot
        self._hand_tracker_pos = hand_tracker_pos
        self._distal_pos_mano = distal_pos_mano
        self._distal_pos_tracker = distal_pos_tracker

        rigidbody_transmat = self._compose_transmat(hand_tracker_rot, hand_tracker_pos)

        # 点匹配
        pos_mano_mean = np.mean(distal_pos_mano, axis=0)
        pos_tracker_mean = np.mean(distal_pos_tracker, axis=0)

        distal_pos_mano_dc = distal_pos_mano - pos_mano_mean
        distal_pos_tracker_dc = distal_pos_tracker - pos_tracker_mean
        if np.linalg.matrix_rank(distal_pos_mano_dc) < 2 or np.linalg.matrix_rank(distal_pos_tracker_dc) < 2:
            raise CalibrationQualityError(
                "Wrist calibration points are degenerate; recapture five distinct fingertip positions")

        w = distal_pos_mano_dc.T @ distal_pos_tracker_dc

        U, S, Vh = np.linalg.svd(w, full_matrices=True)

        rot = Vh.T @ U.T
        if np.linalg.det(rot) < 0.0:
            Vh[-1, :] *= -1.0
            rot = Vh.T @ U.T
        t = pos_tracker_mean - rot @ pos_mano_mean

        fitted = distal_pos_mano @ rot.T + t
        residual_m = np.linalg.norm(fitted - distal_pos_tracker, axis=1)
        rms_error_m = float(np.sqrt(np.mean(residual_m ** 2)))
        if rms_error_m > max_rms_error_m:
            raise CalibrationQualityError(
                f"Wrist calibration RMS {rms_error_m * 1000.0:.1f}mm exceeds "
                f"{max_rms_error_m * 1000.0:.1f}mm")
        self.quality_report = dict(quality_report or {
            "rms_error_mm": rms_error_m * 1000.0,
            "max_error_mm": float(np.max(residual_m) * 1000.0),
            "determinant": float(np.linalg.det(rot)),
        })

        tmp_matrix = np.eye(4)
        tmp_matrix[:3, :3] = rot
        tmp_matrix[:3, 3] = t

        self._t_mat_mano_0 = tmp_matrix
        self._t_mat_rigidbody_0 = rigidbody_transmat
        self._t_mat_inv = np.linalg.inv(rigidbody_transmat) @ self._t_mat_mano_0

    @staticmethod
    def _compose_transmat(rot: R, pos: np.ndarray) -> np.ndarray:
        res = np.eye(4)
        res[:3, :3] = rot.as_matrix()
        res[:3, 3] = pos
        return res

    def encode(self):
        return {
            "hand_tracker_rot": self._hand_tracker_rot.as_quat().tolist(),
            "hand_tracker_pos": self._hand_tracker_pos.tolist(),
            "distal_pos_mano": self._distal_pos_mano.tolist(),
            "distal_pos_tracker": self._distal_pos_tracker.tolist(),
            "quality_report": self.quality_report,
        }

    @classmethod
    def decode(cls, data: dict):
        return cls(
            hand_tracker_rot=R.from_quat(np.array(data['hand_tracker_rot'])),
            hand_tracker_pos=np.array(data['hand_tracker_pos']),
            distal_pos_mano=np.array(data['distal_pos_mano']),
            distal_pos_tracker=np.array(data['distal_pos_tracker']),
            quality_report=data.get('quality_report'),
        )

    def get_wrist_transformation_matrix(
        self,
        rigidbody_rot: R,
        rigidbody_pos: np.ndarray,
    ) -> (R, np.ndarray):
        rigidbody_transmat = self._compose_transmat(rigidbody_rot, rigidbody_pos)
        mano_transformation_matrix = rigidbody_transmat @ self._t_mat_inv

        return R.from_matrix(mano_transformation_matrix[:3, :3]), mano_transformation_matrix[:3, 3]

    def __call__(self, msg: WristTrackerMsg) -> (R, np.ndarray):
        return self.get_wrist_transformation_matrix(msg.rot, msg.pos)


class CalibrationQuatSet(BaseModel):
    # TODO: 使用 Rotation 类型
    base_pose: np.ndarray | list[list[float]] | None = None
    z_rot_pose_1: np.ndarray | list[list[float]] | None = None
    z_rot_pose_2: np.ndarray | list[list[float]] | None = None
    # 追加姿态。旧的 config.json 里没有这两项，为 None 时自动退回两姿态解法。
    roll_pose: np.ndarray | list[list[float]] | None = None
    yaw_pose: np.ndarray | list[list[float]] | None = None

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @field_validator('base_pose', 'z_rot_pose_1', 'z_rot_pose_2', 'roll_pose', 'yaw_pose', mode='before')
    @classmethod
    def check_quat_shape(cls, value: Any) -> Any:
        if value is None:
            return None
        array = np.asarray(value, dtype=float)
        if array.shape != (16, 4):
            raise ValueError(f'The pose must have shape (16, 4), got {array.shape}')
        if np.any(~np.isfinite(array)):
            raise ValueError('The pose contains non-finite quaternion values')
        norms = np.linalg.norm(array, axis=1)
        if np.any(np.abs(norms - 1.0) > 1e-4):
            raise ValueError('Every IMU quaternion must have unit norm')
        return array

    @model_validator(mode='after')
    def check_required_poses(self):
        if self.base_pose is None:
            raise ValueError('base_pose is required')
        return self

    @field_serializer('base_pose', 'z_rot_pose_1', 'z_rot_pose_2', 'roll_pose', 'yaw_pose')
    def serialize_quat(self, value: np.ndarray | list[list[float]] | None) -> list[list[float]] | None:
        if value is None:
            return None
        if hasattr(value, "tolist"):
            return value.tolist()
        return value


class Raw2MANOCalibrator:

    # Pose-specific installation compensation is only a fine correction for
    # fabric/sensor slip.  A larger delta usually means the user pose did not
    # match the synthetic label; applying it verbatim warps unrelated motion.
    MAX_DYNAMIC_CORRECTION_DEG = 35.0
    # A pose-specific target this far from the neutral installation estimate is
    # not a fine slip correction.  Keeping it after clipping can reverse or
    # freeze real flexion, so reject the complete entry before it is stored.
    MAX_DYNAMIC_SOURCE_CORRECTION_DEG = 75.0

    # 拇指安装标定只依据“屈曲”(绕垂直于骨轴的轴)的实测数据，绕骨轴方向的
    # 0°/180° 扭转无法被区分，左右手因此可能解析到不同分支：左手稳定落在
    # ~±180°，右手稳定落在 ~0°。
    #
    # 【策略变更 2026-09-17】原先对右手拇指三个关节(13/14/15)无条件做 180°
    # 扭转翻转以“与左手同支”。但这是一个**离散的二选一假设**：只有当右手的
    # 安装标定确实落在 ~0° 分支时它才对；一旦某次标定落在 ~180° 分支(该分支
    # 解本身不稳定)，翻转会把屈曲方向**二次反转**，表现为握拳时拇指扫向四指
    # 而穿模——正是它本来要修的问题。
    #
    # 现在左右手统一走**同一条代码路径**：右手不再做任何翻转，完全交由安装
    # 标定解出的 L 决定，与左手逐行一致(仅物理镜像的符号差异保留)。因此右手
    # 的拇指逻辑 == 左手逻辑。
    #
    # APPLY_RIGHT_THUMB_TWIST_FLIP 仅作 A/B 回归验证用，默认 False(=统一逻辑)。
    # 确认新逻辑在真机上无问题后，可直接删除该开关与下面的分支。
    _RIGHT_THUMB_TWIST_FLIP = np.array([np.pi, 0.0, 0.0])

    def __init__(self,
                 calibration_quat_set: CalibrationQuatSet,
                 side: MoCapHandIDEnum = MoCapHandIDEnum.RIGHT,
                 local_installation_error: np.ndarray | list[list[float]] | None = None,
                 dynamic_installation_error: dict[str, Any] | None = None,
                 hardware_id: str = "esp-glove-right",
                 quality_report: dict[str, Any] | None = None,
                 root_calibration_id: str | None = None,
                 installation_calibration_id: str | None = None,
                 local_inst_calibrated: bool | None = None,
                 enforce_quality: bool = True,
                 yaw_capture: str = "right",
                 finger_flexion_offset: np.ndarray | list[list[float]] | None = None,
                 root_method: str = ROOT_METHOD_FULL):
        if isinstance(side, str):
            side = MoCapHandIDEnum(side)
        assert side in MoCapHandIDEnum
        self.side = side
        if root_method not in (ROOT_METHOD_FULL, ROOT_METHOD_SIMPLIFIED):
            raise ValueError(f"unknown root calibration method: {root_method!r}")
        self.root_method = root_method
        # "left" = 右手按“水平左转”采集（新向导，翻转 yaw 目标轴以掌心相对）；
        # "right" = 旧行为（右手也右转，不翻转）。decode 从元数据还原。
        self.yaw_capture = str(yaw_capture)
        self.hardware_id = str(hardware_id)
        self._enforce_quality = bool(enforce_quality)
        self.quality_report: dict[str, Any] = dict(quality_report or {})
        self.root_calibration_id = root_calibration_id or str(uuid4())
        self.installation_calibration_id = installation_calibration_id
        self.last_projection_report = PoseProjectionReport((), 0.0)
        self._axislayer = AxisLayerFK(
            mano_assets_root=str(hand_assets_dir()), side=self.side.value)
        self._joint_fa = np.asarray(self._axislayer.transf_parent_mapping)
        self._fk_seq = [1, 4, 7, 10, 13, 2, 5, 8, 11, 14, 3, 6, 9, 12, 15]
        self._delta_rot_fa_rotvec = self._get_rest_pose_coord_diff_matrix()

        self._calibration_quat = calibration_quat_set
        self._base_quat = calibration_quat_set.base_pose
        self._global_installation_error = self._get_global_installation_error(calibration_quat_set)
        # 供 GUI 判断安装标定是否已完成。根标定只建立标定器，此时仍为 False；
        # 从 config.json 恢复出的标定器带有已存的局部误差，视为已完成。
        self.local_inst_calibrated = (
            local_installation_error is not None
            if local_inst_calibrated is None
            else bool(local_inst_calibrated)
        )
        if local_installation_error is None:
            self._local_installation_error = self._get_local_installation_error()
        else:
            self._local_installation_error = self._coerce_local_installation_error(local_installation_error)
        self._dynamic_installation_error = self._bound_dynamic_installation_error(
            self._coerce_dynamic_installation_error(dynamic_installation_error))
        # 思路一：在“向下弯曲”标定中实测到的四指横向偏移 (twist, spread)。
        # 未标定时为全 0（不启用），运行时按弯曲角等比减去。
        if finger_flexion_offset is None:
            self._finger_flexion_offset = np.zeros((16, 3), dtype=float)
        else:
            off = np.asarray(finger_flexion_offset, dtype=float)
            if off.shape != (16, 3):
                raise ValueError(
                    f"finger_flexion_offset must have shape (16, 3), got {off.shape}")
            self._finger_flexion_offset = off.copy()

    def encode(self):
        return {
            "metadata": {
                "schema_version": CALIBRATION_SCHEMA_VERSION,
                "project_version": PROJECT_VERSION,
                "imu_mapping_version": IMU_MAPPING_VERSION,
                "anatomical_frame_version": ANATOMICAL_FRAME_VERSION,
                "hand_model_version": HAND_MODEL_VERSION,
                "hardware_id": self.hardware_id,
                "root_calibration_id": self.root_calibration_id,
                "installation_calibration_id": self.installation_calibration_id,
                "root_yaw_capture": self.yaw_capture,
                **({"root_method": self.root_method} if self.root_method != ROOT_METHOD_FULL else {}),
            },
            "calibration_quat_set": self._calibration_quat.model_dump(),
            "side": self.side,
            "local_installation_error": self._local_installation_error.tolist(),
            "local_inst_calibrated": self.local_inst_calibrated,
            "dynamic_installation_error": self._dynamic_installation_error,
            "finger_flexion_offset": self._finger_flexion_offset.tolist(),
            "quality_report": self.quality_report,
        }

    @classmethod
    def decode(cls, data: dict, expected_side: MoCapHandIDEnum | None = None,
               expected_hardware_id: str | None = None):
        metadata = data.get("metadata")
        if not isinstance(metadata, dict):
            raise ValueError("legacy calibration has no 2.1 compatibility metadata; recalibration is required")
        expected = {
            "schema_version": CALIBRATION_SCHEMA_VERSION,
            "imu_mapping_version": IMU_MAPPING_VERSION,
            "anatomical_frame_version": ANATOMICAL_FRAME_VERSION,
            "hand_model_version": HAND_MODEL_VERSION,
        }
        mismatches = [
            f"{key}: saved={metadata.get(key)!r}, expected={value!r}"
            for key, value in expected.items() if metadata.get(key) != value
        ]
        if expected_hardware_id is not None and metadata.get("hardware_id") != expected_hardware_id:
            mismatches.append(
                f"hardware_id: saved={metadata.get('hardware_id')!r}, expected={expected_hardware_id!r}")
        saved_side = MoCapHandIDEnum(data['side'])
        if expected_side is not None and saved_side != expected_side:
            mismatches.append(f"side: saved={saved_side.value!r}, expected={expected_side.value!r}")
        if mismatches:
            raise ValueError("incompatible calibration: " + "; ".join(mismatches))
        dynamic_installation_error = data.get('dynamic_installation_error')
        quality_report = dict(data.get("quality_report") or {})
        if isinstance(dynamic_installation_error, dict) and dynamic_installation_error:
            # Pose-specific installation offsets were derived from synthetic
            # pose labels. Real straight/together thumbs routinely differed by
            # 100+ degrees, so these entries either got discarded or warped
            # otherwise correct live motion. Fixed mounting comes from pose_0;
            # measured contact calibration owns all pose-dependent correction.
            logger.info(
                "removed obsolete pose-dependent installation overrides: "
                + ", ".join(sorted(dynamic_installation_error)))
        dynamic_installation_error = {}
        if bool(data.get("local_inst_calibrated", False)):
            previous_installation = quality_report.get("installation")
            quality_report["installation"] = {
                "mode": "static_pose_0_only",
                "dynamic_correction": {},
                "pose_dependent_mode": "contact_fine_calibration_only",
            }
            if (metadata.get("root_method") == ROOT_METHOD_SIMPLIFIED
                    and isinstance(previous_installation, dict)
                    and any(key in previous_installation for key in
                            ("capture_source", "captured_frame_count"))):
                count = previous_installation.get("captured_frame_count")
                if (previous_installation.get("capture_source") != "shared-root-level"
                        or type(count) is not int or count != 30):
                    raise ValueError("Invalid shared-level installation provenance")
                quality_report["installation"].update(
                    capture_source="shared-root-level", captured_frame_count=count)
        return cls(
            calibration_quat_set=CalibrationQuatSet(**data['calibration_quat_set']),
            side=saved_side,
            local_installation_error=data.get('local_installation_error'),
            dynamic_installation_error=dynamic_installation_error,
            hardware_id=metadata.get("hardware_id", "esp-glove-right"),
            quality_report=quality_report,
            root_calibration_id=metadata.get("root_calibration_id"),
            installation_calibration_id=metadata.get("installation_calibration_id"),
            local_inst_calibrated=bool(data.get("local_inst_calibrated", False)),
            enforce_quality=True,
            yaw_capture=metadata.get("root_yaw_capture", "right"),
            finger_flexion_offset=data.get("finger_flexion_offset"),
            root_method=metadata.get("root_method", ROOT_METHOD_FULL),
        )

    @property
    def dependency_token(self) -> str:
        return f"{self.root_calibration_id}:{self.installation_calibration_id or 'uninstalled'}"

    def clone(self):
        return self.decode(
            self.encode(), expected_side=self.side, expected_hardware_id=self.hardware_id)

    @staticmethod
    def _coerce_local_installation_error(value: np.ndarray | list[list[float]]) -> np.ndarray:
        local_error = np.asarray(value, dtype=float)
        if local_error.shape != (16, 3):
            raise ValueError(f"local_installation_error must have shape (16, 3), got {local_error.shape}")
        if np.any(~np.isfinite(local_error)):
            raise ValueError("local_installation_error contains non-finite values")
        return local_error.copy()

    @classmethod
    def _coerce_dynamic_installation_error(cls, value: dict[str, Any] | None) -> dict[str, Any]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ValueError("dynamic_installation_error must be a dictionary")

        result: dict[str, Any] = {}
        # joint -> {group: entry_name}。同一 key 分组的条目允许重叠写同一关节，
        # 运行时按显式优先级平滑融合；不同分组重叠仍视为误配并拒绝。
        claimed_joint_ids: dict[int, dict[str, str]] = {}
        for name, entry in value.items():
            if not isinstance(entry, dict):
                raise ValueError(f"dynamic installation entry {name!r} must be a dictionary")
            local_error = cls._coerce_local_installation_error(entry.get("local_installation_error"))
            joint_ids = [int(idx) for idx in entry.get("joint_ids", [])]
            if not joint_ids or any(idx < 0 or idx >= 16 for idx in joint_ids):
                raise ValueError(f"dynamic installation entry {name!r} has invalid joint ids")
            key = str(entry.get("key") or name)  # 无 key 时按自身名互斥
            for joint_idx in joint_ids:
                group_claims = claimed_joint_ids.setdefault(joint_idx, {})
                if group_claims and key not in group_claims:
                    other = "', '".join(group_claims.values())
                    raise ValueError(
                        f"dynamic installation entries '{other}' and {name!r} both write "
                        f"joint {joint_idx} in different groups ('{'/'.join(group_claims)}' "
                        f"vs '{key}'); overlapping corrections are order-dependent")
                group_claims[key] = str(name)
            activation_joint_ids = [
                int(idx) for idx in entry.get("activation_joint_ids", joint_ids)
            ]
            if not activation_joint_ids or any(idx < 0 or idx >= 16 for idx in activation_joint_ids):
                raise ValueError(f"dynamic installation entry {name!r} has invalid activation joint ids")

            max_weight = float(entry.get("max_weight", 1.0))
            activation_start = float(entry.get("activation_start", 0.25))
            activation_full = float(entry.get("activation_full", 0.90))
            default_priority = (
                30 if str(name).startswith("pose_3_") else
                20 if str(name).startswith("pose_2_") else
                10 if str(name).startswith("pose_1_") else 0
            )
            saved_priority = entry.get("priority")
            priority = default_priority if saved_priority is None else int(saved_priority)
            if not (0.0 <= max_weight <= 1.0):
                raise ValueError(f"dynamic installation entry {name!r} max_weight must be in [0, 1]")
            if activation_full <= activation_start:
                raise ValueError(f"dynamic installation entry {name!r} activation_full must be greater than activation_start")

            result[str(name)] = {
                "key": key,
                "joint_ids": joint_ids,
                "activation_joint_ids": activation_joint_ids,
                "local_installation_error": local_error.tolist(),
                "max_weight": max_weight,
                "activation_start": activation_start,
                "activation_full": activation_full,
                "priority": priority,
            }
        return result

    def _bound_dynamic_installation_error(self, value: dict[str, Any]) -> dict[str, Any]:
        """Limit pose-specific correction relative to the neutral calibration.

        The bound is applied while loading as well as while creating a new
        calibration, so an older config with an oversized correction cannot
        silently reintroduce a severely warped pose.
        """
        if not value:
            return {}
        limit_rad = float(np.radians(self.MAX_DYNAMIC_CORRECTION_DEG))
        base_rotations = R.from_rotvec(self._local_installation_error)
        bounded: dict[str, Any] = {}
        clipped_summary: list[str] = []
        for name, source_entry in value.items():
            entry = dict(source_entry)
            target = self._coerce_local_installation_error(
                entry["local_installation_error"])
            clipped_joint_ids: list[int] = []
            for joint_idx in entry["joint_ids"]:
                relative = R.from_rotvec(target[joint_idx]) * base_rotations[joint_idx].inv()
                delta = relative.as_rotvec()
                angle = float(np.linalg.norm(delta))
                if angle > limit_rad + 1e-9:
                    clipped_joint_ids.append(int(joint_idx))
                    target[joint_idx] = (
                        R.from_rotvec(delta * (limit_rad / angle))
                        * base_rotations[joint_idx]
                    ).as_rotvec()
            entry["local_installation_error"] = target.tolist()
            entry["clipped_joint_ids"] = clipped_joint_ids
            bounded[name] = entry
            if clipped_joint_ids:
                clipped_summary.append(f"{name}:{clipped_joint_ids}")
        if clipped_summary:
            logger.warning(
                "oversized dynamic installation corrections were bounded to "
                f"{self.MAX_DYNAMIC_CORRECTION_DEG:.0f}deg: "
                + ", ".join(clipped_summary))
        return bounded

    def _get_rest_pose_coord_diff_matrix(self):
        mano_layer = ManoLayer(
            rot_mode="axisang",
            use_pca=False,
            side=self.side.value,
            center_idx=None,
            flat_hand_mean=True,
            mano_assets_root=str(hand_assets_dir()),
        )
        bs = 1
        # The rest-frame axes must not consume global RNG state.  A random
        # beta vector made later shape fitting depend on how many calibrators
        # had been constructed earlier in the session.
        reference_shape = torch.zeros(bs, 10)
        hand_pose = torch.zeros(bs, 48)
        mano_results: MANOOutput = mano_layer(hand_pose, reference_shape)
        T_g_p = mano_results.transforms_abs
        T_g_a, _, _ = self._axislayer(T_g_p)
        rot_mats = T_g_a[0, :, :3, :3]
        return (R.from_matrix(rot_mats[self._joint_fa]).inv() * R.from_matrix(rot_mats)).as_rotvec()

    def _get_local_installation_error(self) -> np.ndarray:
        return self._get_local_installation_error_by_predefined_pose(np.zeros((16, 3)), np.zeros((16, 3)))

    def reset_local_inst_error(self):
        self._local_installation_error = self._get_local_installation_error()
        self.clear_dynamic_inst_errors()
        self.local_inst_calibrated = False
        self.installation_calibration_id = None

    def _get_local_installation_error_by_predefined_pose(self,
                                                         delta_imu: np.ndarray,
                                                         label_rot: np.ndarray):
        assert delta_imu.shape == (16, 3)
        assert label_rot.shape == (16, 3)

        rotvec_error = np.zeros((16, 3))
        rotvec_mano = np.zeros((16, 3))
        global_inst_error = R.from_rotvec(self._global_installation_error)
        rotvec_mano[0] = (global_inst_error[0] * R.from_rotvec(delta_imu[0]) * global_inst_error[0].inv()).as_rotvec()
        rotvec_error[0] = self._global_installation_error[0]

        for idx in self._fk_seq:
            fa_idx = self._joint_fa[idx]
            pre_rot = R.from_rotvec(rotvec_mano[fa_idx])
            cur_rot = pre_rot * R.from_rotvec(self._delta_rot_fa_rotvec[idx]) * R.from_rotvec(label_rot[idx])
            rotvec_mano[idx] = cur_rot.as_rotvec()
            rotvec_error[idx] = (cur_rot.inv() * R.from_rotvec(self._global_installation_error[idx]) * R.from_rotvec(delta_imu[idx])).as_rotvec()

        return rotvec_error

    # MANO 静息姿态的解剖轴（由模型几何实测）：
    #   +X = 指尖 -> 手腕      +Y = 手背法向      +Z = 小指 -> 食指（即拇指侧）
    #
    # 基准姿态（右手摊平、掌心朝下、指尖朝前）下各方向在物理世界中的像：
    #   -X -> 前方      +Y -> 正上      +Z -> 拇指侧
    # 由此推出各标定动作在 MANO 系中绕哪根轴、转多少：
    #   指尖抬起 = 绕物理左右轴，对应 MANO -Z 方向 +90°，即 (+Z, -90°)
    #   翻掌拇指朝上 = 把 +Z(拇指侧) 转到 +Y(上)，即绕 X 轴 -90°
    #   水平右转   = 绕 +Y(上) 轴 -90°
    #
    # 注意符号：写反会得到一个残差为零的合法解（相差 180° 旋转），
    # 诊断不会告警，但模型的指尖朝向与手背法向会整体反向。
    _ROOT_POSE_AXES = {
        'z_rot_pose_1': (np.array([0.0, 0.0, 1.0]), -np.pi / 2),   # 指尖抬起
        'z_rot_pose_2': (np.array([0.0, 0.0, 1.0]), +np.pi / 2),   # 指尖俯下
        'roll_pose':    (np.array([1.0, 0.0, 0.0]), -np.pi / 2),   # 翻掌，拇指朝上
        'yaw_pose':     (np.array([0.0, 1.0, 0.0]), -np.pi / 2),   # 水平向右转
    }

    def _solve_virtual_frame_kabsch(self, calibration_quat: CalibrationQuatSet):
        """
        用多姿态最小二乘拟合 IMU 世界系 -> MANO 世界系的旋转 V。

        记基准姿态读数为 R0、第 k 个姿态读数为 Rk，则左相对旋转
            A_k = Rk * R0^-1
        与该姿态在 MANO 系中的预期旋转 B_k 满足 A_k = V B_k V^-1，
        故两者转轴满足 a_k = V b_k。对若干组 (b_k, a_k) 做正交 Procrustes
        （Kabsch）即得 V，按转角加权，并强制 det=+1。

        相比原先由 pose_1->pose_2 提取转轴的做法，这里每个姿态相对基准只有
        90°，转轴符号明确；原做法两姿态相差 180°，而 180° 旋转的转轴符号在
        数学上是不确定的，微小扰动就会整体翻转 180°。

        :return: (V, 参与拟合的姿态名列表)；可用姿态不足 2 个时返回 (None, [])
        """
        base = R.from_quat(calibration_quat.base_pose)[0]

        b_list, a_list, w_list, used = [], [], [], []
        for name, (axis_mano, angle) in self._ROOT_POSE_AXES.items():
            # 左右手翻转方向（掌心相对，两手指尖朝内）：
            #   - yaw：yaw_pose 定义的是"水平向右转"（-90°，指尖离开身体中线）。
            #     左手右转恰好指尖朝内，无需翻转；右手按新向导"水平左转"采集，
            #     取反后指尖朝内，符合人体工学。仅在元数据 root_yaw_capture=="left"
            #     时翻转——旧文件（右手也右转）不翻转，运行结果与旧版本完全一致。
            #   - roll：roll_pose 定义"绕指尖轴翻掌、拇指朝上"。从手背朝上翻到
            #     拇指在上时，左手绕指尖轴的物理转向与右手相反，故左手取反。
            #     其余动作按世界方向定义，符号不变。
            if self.side == MoCapHandIDEnum.LEFT and name == "roll_pose":
                angle = -angle
            if (self.side == MoCapHandIDEnum.RIGHT and name == "yaw_pose"
                    and self.yaw_capture == "left"):
                angle = -angle
            quat = getattr(calibration_quat, name, None)
            if quat is None:
                continue
            pose = R.from_quat(np.asarray(quat, dtype=float))[0]
            rel = pose * base.inv()                      # A_k，在 IMU 世界系
            rotvec = rel.as_rotvec()
            ang = np.linalg.norm(rotvec)
            # 转角过小则信噪比太差；过于接近 180° 则转轴符号不可靠，一并剔除
            if ang < np.radians(20.0) or ang > np.radians(160.0):
                logger.warning(
                    f"root calibration pose {name} rotated {np.degrees(ang):.1f}deg "
                    f"from base; expected near 90deg, skipped")
                continue
            a_list.append(rotvec / ang)
            b_list.append(axis_mano * np.sign(angle))
            w_list.append(np.sin(ang))                   # 90° 附近权重最高
            used.append(name)

        if len(a_list) < 2:
            return None, []

        A = np.asarray(a_list).T                          # (3, K) 实测轴
        B = np.asarray(b_list).T                          # (3, K) 预期轴
        W = np.diag(np.asarray(w_list))
        u, _, vt = np.linalg.svd(A @ W @ B.T)
        d = np.sign(np.linalg.det(u @ vt))                # 排除反射解
        V = u @ np.diag([1.0, 1.0, d]) @ vt

        residual = np.degrees(np.arccos(np.clip(
            np.sum(A * (V @ B), axis=0), -1.0, 1.0)))
        detail = ", ".join(f"{n}:{r:.1f}deg" for n, r in zip(used, residual))
        logger.info(
            f"root calibration solved from {len(used)} poses "
            f"({', '.join(used)}); per-axis residual: {detail}")
        if residual.max() > ROOT_AXIS_RESIDUAL_LIMIT_DEG:
            logger.warning(
                f"root calibration axis residual is large "
                f"(max {residual.max():.1f}deg); the pose or channel mapping may be incorrect")
        measured_angles_deg = {
            name: float(np.degrees(np.linalg.norm(
                (R.from_quat(np.asarray(getattr(calibration_quat, name), dtype=float))[0]
                 * base.inv()).as_rotvec())))
            for name in used
        }
        self.quality_report["root"] = {
            "used_poses": list(used),
            "measured_angles_deg": measured_angles_deg,
            "residual_deg": {name: float(value) for name, value in zip(used, residual)},
            "max_residual_deg": float(residual.max()),
            "residual_limit_deg": ROOT_AXIS_RESIDUAL_LIMIT_DEG,
        }
        if self._enforce_quality:
            if len(used) < 3:
                raise CalibrationQualityError(
                    "Root calibration requires at least three valid independent rotations; "
                    "complete the full guided sequence")
            angle_errors = [abs(value - 90.0) for value in measured_angles_deg.values()]
            if max(angle_errors, default=0.0) > ROOT_POSE_ANGLE_WARN_OFF_DEG:
                # 角度偏离 90° 只降低根标定精度，不构成阻断；Kabsch 已按
                # sin(转角) 加权，角度不标准的结果仍可用。改为放行并警告，
                # 避免"动作角度没摆到 90° 就整条标定链路卡死"。
                angles_detail = ", ".join(
                    f"{name}:{value:.0f} deg" for name, value in measured_angles_deg.items())
                logger.warning(
                    "A root-calibration motion differs from 90 degrees by more than "
                    f"{ROOT_POSE_ANGLE_WARN_OFF_DEG:g} degrees (measured {angles_detail}). The result is allowed, "
                    "but accuracy may be reduced.")
            if float(residual.max()) > ROOT_AXIS_RESIDUAL_LIMIT_DEG:
                raise CalibrationQualityError(
                    f"Root calibration axis residual {float(residual.max()):.1f} deg "
                    f"exceeds {ROOT_AXIS_RESIDUAL_LIMIT_DEG:g} deg; the result was rejected")
        return V, used

    # ------------------------------------------------------------------
    # 诊断 + 可选修法：每颗 IMU 各自的世界系
    # ------------------------------------------------------------------
    def _per_imu_root_frames(self, calibration_quat: CalibrationQuatSet):
        """对每颗 IMU 单独做一次根标定 Kabsch，返回 (V_i 列表, 每颗拟合残差, 独立轴秩)。

        轴收集逻辑与 :meth:`_solve_virtual_frame_kabsch` 保持一致（后者只用 imu_0，
        本方法对 16 颗各做一次）。纯计算：不写 quality_report、不影响现有映射。
        """
        base_all = R.from_quat(np.asarray(calibration_quat.base_pose, dtype=float))
        frames: list = []
        residuals: list = []
        axis_ranks: list = []
        for imu in range(16):
            base = base_all[imu]
            a_l, b_l, w_l = [], [], []
            for name, (axis_mano, angle) in self._ROOT_POSE_AXES.items():
                ang_t = angle
                if self.side == MoCapHandIDEnum.LEFT and name == "roll_pose":
                    ang_t = -ang_t
                if (self.side == MoCapHandIDEnum.RIGHT and name == "yaw_pose"
                        and self.yaw_capture == "left"):
                    ang_t = -ang_t
                quat = getattr(calibration_quat, name, None)
                if quat is None:
                    continue
                rel = (R.from_quat(np.asarray(quat, dtype=float))[imu]
                       * base.inv())
                rotvec = rel.as_rotvec()
                ang = float(np.linalg.norm(rotvec))
                if ang < np.radians(20.0) or ang > np.radians(160.0):
                    continue
                a_l.append(rotvec / ang)
                b_l.append(np.asarray(axis_mano, dtype=float) * np.sign(ang_t))
                w_l.append(np.sin(ang))
            if len(a_l) < 2:
                frames.append(None)
                residuals.append(float("nan"))
                axis_ranks.append(0)
                continue
            A = np.asarray(a_l).T
            B = np.asarray(b_l).T
            # Two opposite rotations are only one independent axis. Report
            # observability separately; legacy decoding still keeps its map.
            axis_ranks.append(int(min(np.linalg.matrix_rank(A, tol=0.1),
                                      np.linalg.matrix_rank(B, tol=0.1))))
            Wm = np.diag(np.asarray(w_l))
            u, _, vt = np.linalg.svd(A @ Wm @ B.T)
            d = np.sign(np.linalg.det(u @ vt))
            V = u @ np.diag([1.0, 1.0, d]) @ vt
            frames.append(V)
            residuals.append(float(np.degrees(np.arccos(np.clip(
                np.sum(A * (V @ B), axis=0), -1.0, 1.0))).max()))
        return frames, residuals, axis_ranks

    def _report_per_imu_consistency(self, calibration_quat, V_ref):
        """把「每颗 IMU 世界系相对 imu_0 的偏差」写进 quality_report（纯诊断）。"""
        frames, residuals, axis_ranks = self._per_imu_root_frames(calibration_quat)
        ref = R.from_matrix(V_ref)
        offsets = []
        for V in frames:
            if V is None:
                offsets.append(float("nan"))
                continue
            offsets.append(float(np.degrees(
                (ref.inv() * R.from_matrix(V)).magnitude())))
        report = self.quality_report.setdefault("root", {})
        report["per_imu_axis_rank"] = axis_ranks
        report["axis_rank_singular_value_tolerance"] = 0.1
        finite = [v for v in offsets if not np.isnan(v)]
        report["per_imu_offset_deg"] = [
            None if np.isnan(v) else round(v, 2) for v in offsets]
        report["per_imu_fit_residual_deg"] = [
            None if np.isnan(v) else round(v, 2) for v in residuals]
        report["max_per_imu_offset_deg"] = round(max(finite), 2) if finite else None
        report["mean_per_imu_offset_deg"] = (
            round(float(np.mean(finite)), 2) if finite else None)
        report["per_imu_global_frame_enabled"] = bool(USE_PER_IMU_GLOBAL_FRAME)
        if finite and max(finite) > 10.0:
            worst = int(np.nanargmax(offsets))
            logger.warning(
                f"IMU 世界系一致性偏差较大：imu_{worst} 相对 imu_0 偏 "
                f"{max(finite):.1f}°（中位 {float(np.median(finite)):.1f}°）。"
                "转动/换角度查看时，偏差大的那几根手指会相对其他手指漂移。"
                "建议重做根标定：每个姿势把手型完全固定、静止 1~2 秒再确认。")
        return frames

    def _get_global_installation_error(self, calibration_quat: CalibrationQuatSet) -> np.ndarray:
        base_pose = R.from_quat(calibration_quat.base_pose)
        if self.root_method == ROOT_METHOD_SIMPLIFIED:
            frame, quality = solve_level_up_root(
                calibration_quat.base_pose, calibration_quat.z_rot_pose_1)
            self.quality_report["root"] = quality
            virtual_rot = np.repeat(frame[np.newaxis, :, :], 16, axis=0)
            return (R.from_matrix(virtual_rot).inv() * base_pose).as_rotvec()

        # 优先走多姿态最小二乘解；姿态不足时退回旧的两姿态解法
        V_fit, used = self._solve_virtual_frame_kabsch(calibration_quat)
        if V_fit is not None:
            # 纯诊断：记录每颗 IMU 的世界系一致性（不改动下面的返回值）
            per_imu_frames = self._report_per_imu_consistency(calibration_quat, V_fit)
            if USE_PER_IMU_GLOBAL_FRAME:
                mats = np.stack([
                    per_imu_frames[i] if per_imu_frames[i] is not None else V_fit
                    for i in range(16)])
                return (R.from_matrix(mats).inv() * base_pose).as_rotvec()
            virtual_rot = np.repeat(V_fit[np.newaxis, :, :], 16, axis=0)
            return (R.from_matrix(virtual_rot).inv() * base_pose).as_rotvec()

        if self._enforce_quality:
            raise CalibrationQualityError(
                "Too few valid root poses; the ambiguous legacy two-pose result is not accepted")

        logger.warning(
            "root calibration falling back to the legacy two-pose method; "
            "it derives the axis from a 180deg rotation whose sign is ambiguous "
            "and can flip the whole frame. Capture the roll/yaw poses when possible.")

        z_rot_pose_1 = R.from_quat(calibration_quat.z_rot_pose_1)
        z_rot_pose_2 = R.from_quat(calibration_quat.z_rot_pose_2)

        z_rot = (z_rot_pose_2 * z_rot_pose_1.inv()).as_rotvec()
        z_rot_norm = np.linalg.norm(z_rot, axis=1)
        if z_rot_norm[0] <= 1e-6:
            raise ValueError("vertical root calibration poses are too close for imu_0")

        z_rot_unit = np.zeros_like(z_rot)
        valid_z_rot = z_rot_norm > 1e-6
        z_rot_unit[valid_z_rot] = z_rot[valid_z_rot] / z_rot_norm[valid_z_rot, np.newaxis]

        z_axis = np.asarray([0, 0, 1], dtype=float)
        root_z_rot = z_rot_unit[0]
        root_y_axis = root_z_rot - z_axis * np.sum(root_z_rot * z_axis)
        root_y_axis_norm = np.linalg.norm(root_y_axis)
        if root_y_axis_norm <= 1e-6:
            raise ValueError("vertical root calibration rotation axis is too close to MANO z axis for imu_0")
        root_y_axis = root_y_axis / root_y_axis_norm

        diagnostic_y_axis = np.full((16, 3), np.nan, dtype=float)
        diagnostic_y_axis_norm = np.zeros(16, dtype=float)
        diagnostic_y_axis[valid_z_rot] = (
            z_rot_unit[valid_z_rot]
            - z_axis * np.sum(z_rot_unit[valid_z_rot] * z_axis, axis=1)[:, np.newaxis]
        )
        diagnostic_y_axis_norm[valid_z_rot] = np.linalg.norm(diagnostic_y_axis[valid_z_rot], axis=1)
        valid_y_axis = valid_z_rot & (diagnostic_y_axis_norm > 1e-6)
        diagnostic_y_axis[valid_y_axis] = (
            diagnostic_y_axis[valid_y_axis] / diagnostic_y_axis_norm[valid_y_axis, np.newaxis]
        )
        diagnostic_y_axis[~valid_y_axis] = np.nan
        self._log_root_calibration_axis_consistency(diagnostic_y_axis)

        if self.side == MoCapHandIDEnum.LEFT:
            root_y_axis *= -1

        # 列序采用 fsglove 上游的约定: (Z x p, Z, p)
        #   局部 x -> Z x p      局部 y -> 世界竖直 Z      局部 z -> 实测转轴 p
        # 本项目此前用的是 (p x Z, p, Z)，即把 y/z 的去向对调、x 取反，
        # 两者相差一个 180° 旋转 P = [[-1,0,0],[0,0,1],[0,1,0]]。
        # 该 P 恰好等于 utils.py 中 IMU 轴修正矩阵的“旧值”，两处必须配套修改，
        # 只改一处会导致手指屈曲方向翻转。
        root_x_axis = np.cross(z_axis, root_y_axis)

        root_virtual_rot = np.stack([root_x_axis, z_axis, root_y_axis], axis=1)
        virtual_rot = np.repeat(root_virtual_rot[np.newaxis, :, :], 16, axis=0)
        err_rot = (R.from_matrix(virtual_rot).inv() * base_pose).as_rotvec()
        return err_rot

    @staticmethod
    def _log_root_calibration_axis_consistency(y_axis: np.ndarray):
        if y_axis.shape != (16, 3):
            logger.warning("root calibration produced invalid per-IMU rotation axes")
            return
        finite_axis = np.all(np.isfinite(y_axis), axis=1)
        if not finite_axis[0]:
            logger.warning("root calibration produced invalid imu_0 rotation axis")
            return

        root_axis = y_axis[0]
        angle_deg = np.full(16, np.nan, dtype=float)
        cos_angles = np.clip(y_axis[finite_axis] @ root_axis, -1.0, 1.0)
        angle_deg[finite_axis] = np.degrees(np.arccos(cos_angles))
        summary = ", ".join([
            f"imu_{idx}:{angle_deg[idx]:.1f}deg" if finite_axis[idx] else f"imu_{idx}:invalid"
            for idx in range(16)
        ])
        logger.info(f"root calibration per-IMU axis difference from imu_0: {summary}")

        invalid = [idx for idx in range(1, 16) if not finite_axis[idx]]
        if invalid:
            logger.warning(
                "some finger IMU root-calibration axes were invalid; "
                f"these axes are ignored by imu_0-only root calibration: {invalid}"
            )

        bad = [(idx, angle_deg[idx]) for idx in range(1, 16) if finite_axis[idx] and angle_deg[idx] > 20.0]
        if bad:
            bad_summary = ", ".join([f"imu_{idx}:{angle:.1f}deg" for idx, angle in bad])
            logger.warning(
                "finger IMU root-calibration axes differ greatly from imu_0; "
                "imu_0-only root calibration ignores these finger axes for the root transform. "
                f"Use this only as a diagnostic for finger movement, IMU mapping, or per-sensor mounting: {bad_summary}"
            )

    def estimate_local_inst_error(self,
                                  raw_data: np.ndarray,
                                  pose_rot: np.ndarray) -> np.ndarray:
        """
        :param raw_data: (N, 16, 4) N个姿态的IMU值
        :param pose_rot: (N, 16, 3) N个姿态的预定义旋转向量
        :return: 估计的局部安装误差，形状为 (16, 3)
        """
        raw_data = np.asarray(raw_data, dtype=float)
        pose_rot = np.asarray(pose_rot, dtype=float)
        if raw_data.ndim == 2:
            raw_data = raw_data[np.newaxis, :, :]
        if pose_rot.ndim == 2:
            pose_rot = pose_rot[np.newaxis, :, :]
        if raw_data.shape[1:] != (16, 4):
            raise ValueError(f"raw_data must have shape (N, 16, 4), got {raw_data.shape}")
        if pose_rot.shape[1:] != (16, 3):
            raise ValueError(f"pose_rot must have shape (N, 16, 3), got {pose_rot.shape}")
        if raw_data.shape[0] != pose_rot.shape[0]:
            raise ValueError("raw_data and pose_rot must contain the same number of calibration poses")
        if raw_data.shape[0] == 0:
            raise ValueError("at least one installation calibration pose is required")
        if np.any(~np.isfinite(raw_data)) or np.any(~np.isfinite(pose_rot)):
            raise ValueError("installation calibration input contains non-finite values")

        quat_norm = np.linalg.norm(raw_data, axis=2)
        if np.any(quat_norm <= 1e-6):
            raise ValueError("installation calibration input contains near-zero quaternions")
        raw_data = raw_data / quat_norm[:, :, np.newaxis]

        mano_layer = ManoLayer(
            rot_mode="axisang",
            use_pca=False,
            side=self.side.value,
            center_idx=None,
            flat_hand_mean=True,
            mano_assets_root=str(hand_assets_dir()),
        )
        bs = pose_rot.shape[0]
        zero_shape = torch.zeros(bs, 10)
        hand_pose = torch.from_numpy(pose_rot).reshape(bs, -1).float()
        with torch.no_grad():
            mano_results: MANOOutput = mano_layer(hand_pose, zero_shape)
            T_g_p = mano_results.transforms_abs
            _, _, ee = self._axislayer(T_g_p)

        label_rotvec = R.from_euler("XYZ", ee.reshape(-1, 3).numpy()).as_rotvec().reshape(bs, 16, 3)
        local_installation_error_candidate = np.zeros((bs, 16, 3))
        for i in range(bs):
            delta_imu = (R.from_quat(self._base_quat).inv() * R.from_quat(raw_data[i])).as_rotvec()
            local_installation_error_candidate[i] = self._get_local_installation_error_by_predefined_pose(
                delta_imu,
                label_rotvec[i],
            )

        quats = R.from_rotvec(local_installation_error_candidate.reshape(-1, 3)).as_quat().reshape(bs, 16, 4)
        ref_quat = quats[0:1, :, :]
        same_hemisphere = np.sum(quats * ref_quat, axis=2, keepdims=True) >= 0
        quats = np.where(same_hemisphere, quats, -quats)
        quats_mean = quats.mean(axis=0)
        quats_mean = quats_mean / np.linalg.norm(quats_mean, axis=1)[:, np.newaxis]
        return self._coerce_local_installation_error(R.from_quat(quats_mean).as_rotvec())

    def set_local_inst_error(self, local_installation_error: np.ndarray | list[list[float]]):
        self._local_installation_error = self._coerce_local_installation_error(local_installation_error)
        self.local_inst_calibrated = True
        self.installation_calibration_id = str(uuid4())

    def compute_finger_flexion_offset(self, flex_quats: np.ndarray) -> np.ndarray:
        """思路一：从“向下弯曲”位姿实测四指横向偏移 (twist, spread)。

        :param flex_quats: (16, 4) 完全弯曲(握拳)位姿下的 IMU 四元数。
        :return: (16, 3) 偏移，仅四指关节 (1..12) 的 0/1 列有值，其余为 0。
        """
        flex_quats = np.asarray(flex_quats, dtype=float)
        if flex_quats.shape != (16, 4):
            raise ValueError(f"flex_quats must have shape (16, 4), got {flex_quats.shape}")
        ana = self.get_mano_param(R.from_quat(flex_quats), ana_repr=True,
                                  planarize_fingers=False, use_flexion_offset=False)
        euler = R.from_rotvec(ana).as_euler("XYZ")
        # 质检：四指 MCP 必须确实弯曲（否则实测的是“半握拳”偏移，运行时
        # 会欠校正）。弯曲为正 bend。
        mcp_bend = np.degrees(euler[(1, 4, 7, 10), 2])
        if mcp_bend.min() < 40.0:
            raise ValueError(
                f"fist not flexed enough: MCP bend {np.round(mcp_bend, 1).tolist()}°; "
                "curl all four fingers fully before computing")
        offset = np.zeros((16, 3), dtype=float)
        offset[FINGER_JOINT_IDS, 0] = euler[FINGER_JOINT_IDS, 0]
        offset[FINGER_JOINT_IDS, 1] = euler[FINGER_JOINT_IDS, 1]
        self._finger_flexion_offset = offset
        return offset

    def clear_dynamic_inst_errors(self):
        self._dynamic_installation_error = {}

    def set_dynamic_inst_error(self,
                               name: str,
                               local_installation_error: np.ndarray | list[list[float]],
                               joint_ids: list[int],
                               max_weight: float,
                               activation_start: float,
                               activation_full: float,
                               activation_joint_ids: list[int] | None = None,
                               key: str | None = None,
                               priority: int | None = None):
        target_error = self._coerce_local_installation_error(local_installation_error)
        selected_ids = np.asarray(joint_ids, dtype=int)
        if selected_ids.size == 0:
            raise ValueError("dynamic installation correction requires at least one joint")
        source_delta_deg = np.degrees((
            R.from_rotvec(target_error) *
            R.from_rotvec(self._local_installation_error).inv()
        ).magnitude())
        rejected_ids = [
            int(idx) for idx in selected_ids
            if source_delta_deg[idx] > self.MAX_DYNAMIC_SOURCE_CORRECTION_DEG
        ]
        if rejected_ids:
            logger.warning(
                f"discarded extreme dynamic installation correction {name}: "
                f"joints={rejected_ids}, max={float(np.max(source_delta_deg[selected_ids])):.1f}deg")
            return False

        entry = {
            str(name): {
                "key": str(key) if key is not None else None,
                "joint_ids": list(joint_ids),
                "activation_joint_ids": (
                    list(activation_joint_ids) if activation_joint_ids is not None else list(joint_ids)
                ),
                "local_installation_error": target_error.tolist(),
                "max_weight": float(max_weight),
                "activation_start": float(activation_start),
                "activation_full": float(activation_full),
                "priority": None if priority is None else int(priority),
            }
        }
        candidate = dict(self._dynamic_installation_error)
        candidate.update(entry)
        self._dynamic_installation_error = self._bound_dynamic_installation_error(
            self._coerce_dynamic_installation_error(candidate))
        return True

    @staticmethod
    def _get_dynamic_activation(rotvec_mano: np.ndarray, dynamic_entry: dict[str, Any]) -> float:
        activation_joint_ids = np.asarray(
            dynamic_entry.get("activation_joint_ids", dynamic_entry["joint_ids"]),
            dtype=int,
        )
        # Anatomy representation is XYZ = twist/spread/bend.  Only positive
        # bend may activate slip compensation; twist/spread must not.
        anatomy_euler = R.from_rotvec(rotvec_mano).as_euler("XYZ")
        bend_amount = float(np.mean(np.maximum(anatomy_euler[activation_joint_ids, 2], 0.0)))
        activation_start = float(dynamic_entry["activation_start"])
        activation_full = float(dynamic_entry["activation_full"])
        if bend_amount <= activation_start:
            return 0.0
        ratio = np.clip((bend_amount - activation_start) / (activation_full - activation_start), 0.0, 1.0)
        return float(dynamic_entry["max_weight"]) * float(ratio)

    @staticmethod
    def _blend_local_error(base_rotvec: np.ndarray, target_rotvec: np.ndarray, weight: float) -> np.ndarray:
        if weight <= 0.0:
            return base_rotvec
        if weight >= 1.0:
            return target_rotvec
        base_rot = R.from_rotvec(base_rotvec)
        target_rot = R.from_rotvec(target_rotvec)
        relative_rot = target_rot * base_rot.inv()
        return (R.from_rotvec(relative_rot.as_rotvec() * weight) * base_rot).as_rotvec()

    def _get_effective_local_inst_error(self, rotvec_mano: np.ndarray) -> np.ndarray:
        if not self._dynamic_installation_error:
            return self._local_installation_error

        # Collect first, then resolve per joint and priority.  This makes the
        # result independent of JSON/dict insertion order.  Higher-priority
        # corrections cross-fade over lower-priority corrections.
        active_by_joint: dict[int, list[tuple[int, float, np.ndarray]]] = {}
        for dynamic_entry in self._dynamic_installation_error.values():
            activation = self._get_dynamic_activation(rotvec_mano, dynamic_entry)
            if activation <= 0.0:
                continue
            target_error = self._coerce_local_installation_error(dynamic_entry["local_installation_error"])
            for joint_idx in dynamic_entry["joint_ids"]:
                active_by_joint.setdefault(int(joint_idx), []).append((
                    int(dynamic_entry.get("priority", 0)),
                    float(activation),
                    target_error[joint_idx],
                ))

        effective_error = self._local_installation_error.copy()
        for joint_idx, contributions in active_by_joint.items():
            base = self._local_installation_error[joint_idx]
            current = base
            for priority in sorted({item[0] for item in contributions}):
                level = [item for item in contributions if item[0] == priority]
                total_weight = sum(item[1] for item in level)
                if total_weight <= 0.0:
                    continue
                base_rot = R.from_rotvec(base)
                mean_delta = sum(
                    (R.from_rotvec(target) * base_rot.inv()).as_rotvec() * weight
                    for _, weight, target in level
                ) / total_weight
                level_target = (
                    R.from_rotvec(mean_delta) * base_rot).as_rotvec()
                current = self._blend_local_error(
                    current, level_target, max(item[1] for item in level))
            effective_error[joint_idx] = current
        return effective_error

    def get_dynamic_activation_report(self, rotations: R) -> dict:
        """返回当前姿态下动态安装误差修正的激活诊断信息。

        激活信号取自未施加动态修正的 rotvec（与运行时一致），用于在 GUI 里
        实时核对“手势是否触发了对应姿态的修正”。返回:

        - ``thumb_z_mean_rad``: 拇指三关节(13/14/15)解剖欧拉角 Z 的均值。
        - ``weights``: 每条动态修正(name)的激活权重(0..max_weight)。
        - ``by_pose``: 按 pose_1/pose_2 分组的最大激活权重。
        """
        delta_imu = R.from_quat(self._base_quat).inv() * rotations
        rotvec_mano = self._compute_rotvec_mano(delta_imu, self._local_installation_error)
        anatomy_euler = R.from_rotvec(rotvec_mano).as_euler("XYZ")
        thumb_z = float(np.mean(np.maximum(anatomy_euler[13:16, 2], 0.0)))
        weights = {
            name: self._get_dynamic_activation(rotvec_mano, entry)
            for name, entry in self._dynamic_installation_error.items()
        }
        by_pose: dict[str, float] = {}
        for name, weight in weights.items():
            pose = name[:6]  # "pose_1_index" / "pose_2_thumb_base" -> "pose_1"/"pose_2"
            by_pose[pose] = max(by_pose.get(pose, 0.0), weight)
        return {
            "thumb_z_mean_rad": thumb_z,
            "weights": weights,
            "by_pose": by_pose,
        }

    def _compute_rotvec_mano(self, delta_imu: R, local_installation_error: np.ndarray) -> np.ndarray:
        rotvec_mano = np.zeros((16, 3))
        rotvec_fk = np.zeros_like(rotvec_mano)

        global_inst_error = R.from_rotvec(self._global_installation_error)
        local_inst_error = R.from_rotvec(local_installation_error)

        # 左右手统一：默认不做拇指扭转翻转，右手与左手走完全相同的路径。
        # 仅当 A/B 开关打开时才恢复旧的右手翻转行为，见类常量注释。
        if APPLY_RIGHT_THUMB_TWIST_FLIP and self.side == MoCapHandIDEnum.RIGHT:
            flip = R.from_rotvec(self._RIGHT_THUMB_TWIST_FLIP)
            global_rotvec = self._global_installation_error.copy()
            local_rotvec = local_installation_error.copy()
            for joint_idx in (13, 14, 15):
                local = R.from_rotvec(local_rotvec[joint_idx])
                global_ = R.from_rotvec(global_rotvec[joint_idx])
                local_rotvec[joint_idx] = (flip * local).as_rotvec()
                global_rotvec[joint_idx] = (
                    global_ * (local.inv() * flip * local)).as_rotvec()
            global_inst_error = R.from_rotvec(global_rotvec)
            local_inst_error = R.from_rotvec(local_rotvec)

        rotvec_mano[0] = (global_inst_error[0] * delta_imu[0] * local_inst_error[0].inv()).as_rotvec()
        rotvec_fk[0] = R.from_rotvec(rotvec_mano[0]).as_rotvec()

        for idx in self._fk_seq:
            fa_idx = self._joint_fa[idx]
            pre_rot = R.from_rotvec(rotvec_fk[fa_idx])
            cur_rot = pre_rot * R.from_rotvec(self._delta_rot_fa_rotvec[idx])
            rotvec_mano[idx] = (cur_rot.inv() * global_inst_error[idx] * delta_imu[idx] * local_inst_error[idx].inv()).as_rotvec()
            rotvec_fk[idx] = (cur_rot * R.from_rotvec(rotvec_mano[idx])).as_rotvec()

        return rotvec_mano

    def correct_local_inst_error(self,
                                 raw_data: np.ndarray,
                                 pose_rot: np.ndarray):
        """
        :param raw_data: (N, 16, 4) N个姿态的IMU值
        :param pose_rot: (N, 16, 3) N个姿态的预定义旋转向量
        """
        self.set_local_inst_error(self.estimate_local_inst_error(raw_data, pose_rot))

    def get_mano_param(self, rotations: R, ana_repr: bool = False, map_to_world: bool = False,
                       planarize_fingers: bool = True,
                       use_flexion_offset: bool | None = None) -> torch.Tensor:
        assert len(rotations) == 16

        delta_imu = R.from_quat(self._base_quat).inv() * rotations
        rotvec_mano = self._compute_rotvec_mano(delta_imu, self._local_installation_error)
        effective_local_error = self._get_effective_local_inst_error(rotvec_mano)
        if not np.allclose(effective_local_error, self._local_installation_error):
            rotvec_mano = self._compute_rotvec_mano(delta_imu, effective_local_error)

        rotvec_mano, self.last_projection_report = project_anatomical_rotvec(rotvec_mano)

        # 思路一(实测握拳横向偏移)只在“完全握拳”这一个位姿下测得：运行时对指/半握拳
        # 等弯曲位姿的真实横向泄漏与标定值并不相同，固定偏移会过度/不足校正——表现为
        # 四指对指时漂移(尤其横向偏移巨大的小指)、以及握拳时四指被推挤而与拇指穿模。
        # 因此默认(use_flexion_offset=None)不启用实测偏移，改用与位姿无关的
        # planarize_four_fingers(思路三)兜底。此处阈值保持 1.0(弧度=57.3°)，实测偏移
        # 最大约 0.76 rad，恒为 False，即默认恒走 planarize。
        has_offset = bool(np.max(np.abs(self._finger_flexion_offset[:, 0:2])) >= 1.0)
        want_offset = has_offset if use_flexion_offset is None else bool(use_flexion_offset)
        if want_offset and has_offset:
            rotvec_mano = apply_flexion_offset(rotvec_mano, self._finger_flexion_offset)
        elif planarize_fingers:
            rotvec_mano = planarize_four_fingers(rotvec_mano)
        if planarize_fingers:
            # 食指横向兜底只在“运行输出”路径生效；测量原始偏移(planarize_fingers=
            # False)时不得压平，否则 compute_finger_flexion_offset 会测到 ~0。
            rotvec_mano = planarize_index_lateral(rotvec_mano)

        if ana_repr:
            return torch.from_numpy(rotvec_mano)

        ana_euler = R.from_rotvec(rotvec_mano).as_euler('XYZ').reshape(1, 16, 3)
        rot_dest_input = self._axislayer.compose(torch.from_numpy(ana_euler).float())[0]
        rot_dest_input = correct_mano_axis_mapping(rot_dest_input)

        if map_to_world:
            corrected_root = correct_mano_axis_mapping(rotvec_mano[0])
            rot_dest_input[0] = torch.from_numpy(frame_mano_to_world(R.from_rotvec(corrected_root)).as_rotvec())
        else:
            rot_dest_input[0] = torch.from_numpy(correct_mano_axis_mapping(rotvec_mano[0]))

        return rot_dest_input

    def __call__(self, rotation: R, ana_repr: bool = False, map_to_world: bool = False,
                 planarize_fingers: bool = True,
                 use_flexion_offset: bool | None = None) -> torch.Tensor:
        return self.get_mano_param(rotation, ana_repr, map_to_world,
                                   planarize_fingers, use_flexion_offset)



# Split out to stay under PyArmor's per-file limit; re-exported here so that
# every existing ``from algorithm.hand.calibration import ...`` keeps working.
from algorithm.hand.contact_calibration import (  # noqa: E402
    ContactConstraintCalibrator,
    FingertipContactRefiner,
    GPRInstallationCalibrator,
    InstallationParams,
    get_vr_rotation,
    keypoints_verts_ids,
    point_match,
)
