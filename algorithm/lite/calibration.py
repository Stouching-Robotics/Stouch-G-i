"""Numpy port of ``modules/hand/calibration.Raw2MANOCalibrator``.

The heavy GUI requires ``get_mano_param`` to return a torch tensor, so the
original module is left untouched.  This class reproduces the exact same
algebra with numpy and returns numpy arrays, for the lightweight
``glove_21_live_lite.py`` runtime.  Includes a numpy port of the v5 contact
constraints runtime path (``ContactConstraintCalibratorNumPy``).  The offline
``fit()`` solver is not ported.
"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import numpy as np
from loguru import logger
from scipy.spatial.transform import Rotation as R

from algorithm.lite.hand import AxisLayerFKNumPy, HandNumpy
from common.calibration_root import ROOT_METHOD_FULL, ROOT_METHOD_SIMPLIFIED, solve_level_up_root
from common.calibration_limits import ROOT_AXIS_RESIDUAL_LIMIT_DEG, ROOT_POSE_ANGLE_WARN_OFF_DEG
from common.enums import MoCapHandIDEnum
from algorithm.hand.safety import (
    FINGER_JOINT_IDS,
    PoseProjectionReport,
    apply_flexion_offset,
    planarize_four_fingers,
    planarize_index_lateral,
    project_anatomical_rotvec,
)
from algorithm.utils import correct_mano_axis_mapping, frame_mano_to_world
from common.version import (
    ANATOMICAL_FRAME_VERSION,
    CALIBRATION_SCHEMA_VERSION,
    IMU_MAPPING_VERSION,
    HAND_MODEL_VERSION,
    PROJECT_VERSION,
)


class CalibrationQualityError(ValueError):
    """Raised when a root calibration fails its quality gates."""


# 当前向导约定：右手根部标定的 yaw 动作按“水平左转”采集（掌心相对、指尖朝内）。
# 写入标定文件元数据 root_yaw_capture，运行时 decode 依此决定是否翻转 yaw 目标轴。
# 旧文件无该字段 → 视为 "right"（旧流程右手也是右转），保持运行结果不变。
RIGHT_YAW_CAPTURE_DIRECTION = "left"

# 左右手拇指逻辑统一开关（2026-09-17）。语义与 algorithm/hand/calibration.py
# 中的同名常量完全一致，两处必须同时修改，否则标定侧与运行侧会解出不同的拇指姿态。
#
# False（默认）= 右手与左手走**完全相同**的拇指映射路径：不做 180° 扭转翻转，
#                屈曲方向完全由安装标定解出的 local_installation_error 决定。
# True          = 恢复旧行为：右手拇指关节 13/14/15 额外做 180° 扭转翻转。
#
# 该开关只影响右手，左手在任何取值下行为都不变。
APPLY_RIGHT_THUMB_TWIST_FLIP = False

# 每颗 IMU 独立世界系拟合开关（2026-09-18）。
#
# 背景：手套 16 颗 BNO055 各自建立自己的世界系；它们的航向基准并不完全一致
# （实测中位 4~7°、最大 8~14°，且集中在拇指 13/14/15 与小指 8/9）。
# 现行映射用【只用 imu_0 拟合出的单一 V】给全部 16 颗关节算全局安装误差，
# 于是手腕旋转时，世界系偏得多的那几颗 IMU 会让对应手指相对其他手指漂移
# ——表现为"保持对指姿势转动/换角度看，四指与拇指错位"。
#
# False（默认）= 完全沿用现行映射，逐位不变。
# True          = 每颗 IMU 用自己拟合的 V_i 计算全局安装误差（实测泄漏降 22~45%）。
#
# !!! 打开后 local_installation_error 必须重新标定，否则与新的 G 不配套 !!!
# !!! 必须与 algorithm/hand/calibration.py 中的同名常量保持一致 !!!
USE_PER_IMU_GLOBAL_FRAME = False


class CalibrationQuatSetNumPy:
    """Plain-numpy analogue of ``CalibrationQuatSet`` (a pydantic model)."""

    def __init__(self, base_pose, z_rot_pose_1=None, z_rot_pose_2=None,
                 roll_pose=None, yaw_pose=None):
        self.base_pose = self._coerce("base_pose", base_pose, required=True)
        self.z_rot_pose_1 = self._coerce("z_rot_pose_1", z_rot_pose_1)
        self.z_rot_pose_2 = self._coerce("z_rot_pose_2", z_rot_pose_2)
        self.roll_pose = self._coerce("roll_pose", roll_pose)
        self.yaw_pose = self._coerce("yaw_pose", yaw_pose)

    @staticmethod
    def _coerce(name: str, value, required: bool = False) -> np.ndarray | None:
        if value is None:
            if required:
                raise ValueError("base_pose is required")
            return None
        array = np.asarray(value, dtype=float)
        if array.shape != (16, 4):
            raise ValueError(f"The pose must have shape (16, 4), got {array.shape}")
        if np.any(~np.isfinite(array)):
            raise ValueError("The pose contains non-finite quaternion values")
        norms = np.linalg.norm(array, axis=1)
        if np.any(np.abs(norms - 1.0) > 1e-4):
            raise ValueError("Every IMU quaternion must have unit norm")
        return array

    def to_dict(self) -> dict:
        return {
            "base_pose": None if self.base_pose is None else self.base_pose.tolist(),
            "z_rot_pose_1": None if self.z_rot_pose_1 is None else self.z_rot_pose_1.tolist(),
            "z_rot_pose_2": None if self.z_rot_pose_2 is None else self.z_rot_pose_2.tolist(),
            "roll_pose": None if self.roll_pose is None else self.roll_pose.tolist(),
            "yaw_pose": None if self.yaw_pose is None else self.yaw_pose.tolist(),
        }


class Raw2MANOCalibratorNumPy:
    """Numpy port of ``Raw2MANOCalibrator`` for the lightweight runtime."""

    # Identical limits to the torch class.
    MAX_DYNAMIC_CORRECTION_DEG = 35.0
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
    # 标定解出的 L 决定，与左手逐行一致(仅物理镜像的符号差异保留)。
    #
    # 开关语义见本模块顶部的 APPLY_RIGHT_THUMB_TWIST_FLIP，必须与 torch 侧一致。
    _RIGHT_THUMB_TWIST_FLIP = np.array([np.pi, 0.0, 0.0])

    # MANO rest-pose anatomy axes (from the mesh geometry).
    _ROOT_POSE_AXES = {
        'z_rot_pose_1': (np.array([0.0, 0.0, 1.0]), -np.pi / 2),
        'z_rot_pose_2': (np.array([0.0, 0.0, 1.0]), +np.pi / 2),
        'roll_pose':    (np.array([1.0, 0.0, 0.0]), -np.pi / 2),
        'yaw_pose':     (np.array([0.0, 1.0, 0.0]), -np.pi / 2),
    }

    def __init__(self,
                 calibration_quat_set: CalibrationQuatSetNumPy,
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
        self._axislayer = AxisLayerFKNumPy(
            side=self.side.value, npz_path="assets/hand")
        self._joint_fa = np.asarray(self._axislayer.transf_parent_mapping, dtype=int)
        self._fk_seq = [1, 4, 7, 10, 13, 2, 5, 8, 11, 14, 3, 6, 9, 12, 15]
        self._delta_rot_fa_rotvec = self._get_rest_pose_coord_diff_matrix()

        self._calibration_quat = calibration_quat_set
        self._base_quat = calibration_quat_set.base_pose
        self._global_installation_error = self._get_global_installation_error(calibration_quat_set)
        self.local_inst_calibrated = (
            local_installation_error is not None
            if local_inst_calibrated is None
            else bool(local_inst_calibrated)
        )
        if local_installation_error is None:
            self._local_installation_error = self._get_local_installation_error()
        else:
            self._local_installation_error = self._coerce_local_installation_error(
                local_installation_error)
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

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------
    def encode(self) -> dict:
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
            "calibration_quat_set": self._calibration_quat.to_dict(),
            "side": self.side.value,
            "local_installation_error": self._local_installation_error.tolist(),
            "local_inst_calibrated": self.local_inst_calibrated,
            "dynamic_installation_error": self._dynamic_installation_error,
            "finger_flexion_offset": self._finger_flexion_offset.tolist(),
            "quality_report": self.quality_report,
        }

    @classmethod
    def decode(cls, data: dict,
               expected_side: MoCapHandIDEnum | None = None,
               expected_hardware_id: str | None = None) -> "Raw2MANOCalibratorNumPy":
        metadata = data.get("metadata")
        if not isinstance(metadata, dict):
            raise ValueError(
                "legacy calibration has no 2.1 compatibility metadata; recalibration is required")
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
            calibration_quat_set=CalibrationQuatSetNumPy(**data['calibration_quat_set']),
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

    @staticmethod
    def _coerce_local_installation_error(value) -> np.ndarray:
        local_error = np.asarray(value, dtype=float)
        if local_error.shape != (16, 3):
            raise ValueError(
                f"local_installation_error must have shape (16, 3), got {local_error.shape}")
        if np.any(~np.isfinite(local_error)):
            raise ValueError("local_installation_error contains non-finite values")
        return local_error.copy()

    # ------------------------------------------------------------------
    # Rest-pose coordinate difference (MANO anatomy axes)
    # ------------------------------------------------------------------
    def _get_rest_pose_coord_diff_matrix(self):
        mano_layer = HandNumpy(side=self.side.value, npz_path="assets/hand")
        zero_pose = np.zeros((16, 3), dtype=np.float64)
        tmpl = mano_layer._skin(zero_pose, np.zeros(10, dtype=np.float64))
        T_g_p = tmpl["transforms_abs"]                    # (16, 4, 4)
        T_g_a, _, _ = self._axislayer.forward(T_g_p)
        rot_mats = T_g_a[:, :3, :3]                       # (16, 3, 3)
        return (
            R.from_matrix(rot_mats[self._joint_fa]).inv()
            * R.from_matrix(rot_mats)
        ).as_rotvec()

    # ------------------------------------------------------------------
    # Local installation error estimation
    # ------------------------------------------------------------------
    def _get_local_installation_error(self) -> np.ndarray:
        return self._get_local_installation_error_by_predefined_pose(
            np.zeros((16, 3)), np.zeros((16, 3)))

    def _get_local_installation_error_by_predefined_pose(self,
                                                         delta_imu: np.ndarray,
                                                         label_rot: np.ndarray) -> np.ndarray:
        assert delta_imu.shape == (16, 3)
        assert label_rot.shape == (16, 3)

        rotvec_error = np.zeros((16, 3))
        rotvec_mano = np.zeros((16, 3))
        global_inst_error = R.from_rotvec(self._global_installation_error)
        rotvec_mano[0] = (
            global_inst_error[0] * R.from_rotvec(delta_imu[0]) * global_inst_error[0].inv()
        ).as_rotvec()
        rotvec_error[0] = self._global_installation_error[0]

        for idx in self._fk_seq:
            fa_idx = self._joint_fa[idx]
            pre_rot = R.from_rotvec(rotvec_mano[fa_idx])
            cur_rot = pre_rot * R.from_rotvec(self._delta_rot_fa_rotvec[idx]) * R.from_rotvec(label_rot[idx])
            rotvec_mano[idx] = cur_rot.as_rotvec()
            rotvec_error[idx] = (
                cur_rot.inv() * R.from_rotvec(self._global_installation_error[idx])
                * R.from_rotvec(delta_imu[idx])
            ).as_rotvec()
        return rotvec_error

    def estimate_local_inst_error(self,
                                  raw_data: np.ndarray,
                                  pose_rot: np.ndarray) -> np.ndarray:
        """(N,16,4) IMU quats and (N,16,3) label rotvecs -> (16,3) error."""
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

        mano_layer = HandNumpy(side=self.side.value, npz_path="assets/hand")
        bs = pose_rot.shape[0]
        label_rotvec = np.zeros((bs, 16, 3))
        for i in range(bs):
            tmpl = mano_layer._skin(pose_rot[i], np.zeros(10, dtype=np.float64))
            T_g_p = tmpl["transforms_abs"]
            _, _, ee = self._axislayer.forward(T_g_p)
            label_rotvec[i] = ee
        label_rotvec = (
            R.from_euler("XYZ", label_rotvec.reshape(-1, 3))
            .as_rotvec()
            .reshape(bs, 16, 3)
        )

        local_installation_error_candidate = np.zeros((bs, 16, 3))
        for i in range(bs):
            delta_imu = (
                R.from_quat(self._base_quat).inv() * R.from_quat(raw_data[i])
            ).as_rotvec()
            local_installation_error_candidate[i] = (
                self._get_local_installation_error_by_predefined_pose(
                    delta_imu, label_rotvec[i]))

        quats = (
            R.from_rotvec(local_installation_error_candidate.reshape(-1, 3))
            .as_quat()
            .reshape(bs, 16, 4)
        )
        ref_quat = quats[0:1, :, :]
        same_hemisphere = np.sum(quats * ref_quat, axis=2, keepdims=True) >= 0
        quats = np.where(same_hemisphere, quats, -quats)
        quats_mean = quats.mean(axis=0)
        quats_mean = quats_mean / np.linalg.norm(quats_mean, axis=1)[:, np.newaxis]
        return self._coerce_local_installation_error(R.from_quat(quats_mean).as_rotvec())

    def set_local_inst_error(self, local_installation_error):
        self._local_installation_error = self._coerce_local_installation_error(
            local_installation_error)
        self.local_inst_calibrated = True
        self.installation_calibration_id = str(uuid4())

    def compute_finger_flexion_offset(self, flex_quats: np.ndarray) -> np.ndarray:
        """思路一：从“向下弯曲”位姿实测四指横向偏移 (twist, spread)。

        :param flex_quats: (16, 4) 完全弯曲(握拳)位姿下的 IMU 四元数。
        :return: (16, 3) 偏移，仅四指关节 (1..12) 的 0/1 列有值，其余为 0。
            测量时关闭 planarize/apply 校正，得到“原始”横向泄漏量。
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

    # ------------------------------------------------------------------
    # Root calibration (Kabsch)
    # ------------------------------------------------------------------
    def _solve_virtual_frame_kabsch(self, calibration_quat: CalibrationQuatSetNumPy):
        """Multi-pose least-squares fit of IMU world frame -> MANO world frame."""
        base = R.from_quat(calibration_quat.base_pose)[0]

        b_list, a_list, w_list, used = [], [], [], []
        for name, (axis_mano, angle) in self._ROOT_POSE_AXES.items():
            # 左右手翻转方向（掌心相对，两手指尖朝内）：
            #   - yaw：yaw_pose 定义"水平向右转"（-90°，指尖离开身体中线）。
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
            rel = pose * base.inv()
            rotvec = rel.as_rotvec()
            ang = np.linalg.norm(rotvec)
            if ang < np.radians(20.0) or ang > np.radians(160.0):
                logger.warning(
                    f"root calibration pose {name} rotated {np.degrees(ang):.1f}deg "
                    f"from base; expected near 90deg, skipped")
                continue
            a_list.append(rotvec / ang)
            b_list.append(axis_mano * np.sign(angle))
            w_list.append(np.sin(ang))
            used.append(name)

        if len(a_list) < 2:
            return None, []

        A = np.asarray(a_list).T
        B = np.asarray(b_list).T
        W = np.diag(np.asarray(w_list))
        u, _, vt = np.linalg.svd(A @ W @ B.T)
        d = np.sign(np.linalg.det(u @ vt))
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
                f"(max {residual.max():.1f}deg); 姿势可能没摆到位或通道映射有误")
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
                    "根标定至少需要三个有效且相互独立的旋转姿态，请完成完整向导")
            angle_errors = [abs(value - 90.0) for value in measured_angles_deg.values()]
            if max(angle_errors, default=0.0) > ROOT_POSE_ANGLE_WARN_OFF_DEG:
                angles_detail = ", ".join(
                    f"{name}:{value:.0f}°" for name, value in measured_angles_deg.items())
                logger.warning(
                    f"根标定动作角度偏离 90° 超过 {ROOT_POSE_ANGLE_WARN_OFF_DEG:g}°（实测 {angles_detail}），已放行；"
                    "角度不标准会降低根标定精度，建议按向导尽量转到 90°")
            if float(residual.max()) > ROOT_AXIS_RESIDUAL_LIMIT_DEG:
                raise CalibrationQualityError(
                    f"根标定轴残差 {float(residual.max()):.1f}° 超过 {ROOT_AXIS_RESIDUAL_LIMIT_DEG:g}°，结果未采用")
        return V, used

    # ------------------------------------------------------------------
    # 诊断 + 可选修法：每颗 IMU 各自的世界系
    # ------------------------------------------------------------------
    def _per_imu_root_frames(self, calibration_quat: CalibrationQuatSetNumPy):
        """对每颗 IMU 单独做一次根标定 Kabsch，返回 (V_i 列表, 每颗拟合残差, 独立轴秩)。

        轴收集逻辑与 :meth:`_solve_virtual_frame_kabsch` 保持一致（后者只用 imu_0，
        本方法对 16 颗各做一次）。纯计算：不写 quality_report、不影响现有映射。
        """
        base_all = R.from_quat(calibration_quat.base_pose)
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
                rel = R.from_quat(np.asarray(quat, dtype=float))[imu] * base.inv()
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
        """把「每颗 IMU 世界系相对 imu_0 的偏差」写进 quality_report（纯诊断）。

        偏差大 = 该 IMU 的航向基准与手腕不一致 = 转动/换角度看时这根手指会漂。
        """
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

    def _get_global_installation_error(self, calibration_quat: CalibrationQuatSetNumPy) -> np.ndarray:
        base_pose = R.from_quat(calibration_quat.base_pose)
        if self.root_method == ROOT_METHOD_SIMPLIFIED:
            frame, quality = solve_level_up_root(
                calibration_quat.base_pose, calibration_quat.z_rot_pose_1)
            self.quality_report["root"] = quality
            virtual_rot = np.repeat(frame[np.newaxis, :, :], 16, axis=0)
            return (R.from_matrix(virtual_rot).inv() * base_pose).as_rotvec()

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
                "根标定有效姿态不足，2.1 不再采用存在 180° 翻转歧义的旧两姿态结果")

        logger.warning(
            "root calibration falling back to the legacy two-pose method; "
            "it derives the axis from a 180deg rotation whose sign is ambiguous "
            "and can flip the whole frame. 建议补做 roll / yaw 姿态。")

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
            raise ValueError(
                "vertical root calibration rotation axis is too close to MANO z axis for imu_0")
        root_y_axis = root_y_axis / root_y_axis_norm

        if self.side == MoCapHandIDEnum.LEFT:
            root_y_axis *= -1

        # Column order follows fsglove upstream: (Z x p, Z, p).
        root_x_axis = np.cross(z_axis, root_y_axis)
        root_virtual_rot = np.stack([root_x_axis, z_axis, root_y_axis], axis=1)
        virtual_rot = np.repeat(root_virtual_rot[np.newaxis, :, :], 16, axis=0)
        err_rot = (R.from_matrix(virtual_rot).inv() * base_pose).as_rotvec()
        return err_rot

    # ------------------------------------------------------------------
    # Dynamic installation errors (empty in the live path, kept for parity)
    # ------------------------------------------------------------------
    @classmethod
    def _coerce_dynamic_installation_error(cls, value: dict[str, Any] | None) -> dict[str, Any]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ValueError("dynamic_installation_error must be a dictionary")

        result: dict[str, Any] = {}
        claimed_joint_ids: dict[int, dict[str, str]] = {}
        for name, entry in value.items():
            if not isinstance(entry, dict):
                raise ValueError(f"dynamic installation entry {name!r} must be a dictionary")
            local_error = cls._coerce_local_installation_error(entry.get("local_installation_error"))
            joint_ids = [int(idx) for idx in entry.get("joint_ids", [])]
            if not joint_ids or any(idx < 0 or idx >= 16 for idx in joint_ids):
                raise ValueError(f"dynamic installation entry {name!r} has invalid joint ids")
            key = str(entry.get("key") or name)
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
                raise ValueError(
                    f"dynamic installation entry {name!r} activation_full must be greater than activation_start")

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
        if not value:
            return {}
        limit_rad = float(np.radians(self.MAX_DYNAMIC_CORRECTION_DEG))
        base_rotations = R.from_rotvec(self._local_installation_error)
        bounded: dict[str, Any] = {}
        clipped_summary: list[str] = []
        for name, source_entry in value.items():
            entry = dict(source_entry)
            target = self._coerce_local_installation_error(entry["local_installation_error"])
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

    @staticmethod
    def _get_dynamic_activation(rotvec_mano: np.ndarray, dynamic_entry: dict[str, Any]) -> float:
        activation_joint_ids = np.asarray(
            dynamic_entry.get("activation_joint_ids", dynamic_entry["joint_ids"]),
            dtype=int,
        )
        anatomy_euler = R.from_rotvec(rotvec_mano).as_euler("XYZ")
        bend_amount = float(np.mean(np.maximum(anatomy_euler[activation_joint_ids, 2], 0.0)))
        activation_start = float(dynamic_entry["activation_start"])
        activation_full = float(dynamic_entry["activation_full"])
        if bend_amount <= activation_start:
            return 0.0
        ratio = np.clip(
            (bend_amount - activation_start) / (activation_full - activation_start), 0.0, 1.0)
        return float(dynamic_entry["max_weight"]) * float(ratio)

    @staticmethod
    def _blend_local_error(base_rotvec: np.ndarray, target_rotvec: np.ndarray,
                           weight: float) -> np.ndarray:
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

        active_by_joint: dict[int, list[tuple[int, float, np.ndarray]]] = {}
        for dynamic_entry in self._dynamic_installation_error.values():
            activation = self._get_dynamic_activation(rotvec_mano, dynamic_entry)
            if activation <= 0.0:
                continue
            target_error = self._coerce_local_installation_error(
                dynamic_entry["local_installation_error"])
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

    # ------------------------------------------------------------------
    # Runtime path
    # ------------------------------------------------------------------
    def _compute_rotvec_mano(self, delta_imu: R,
                             local_installation_error: np.ndarray) -> np.ndarray:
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

        rotvec_mano[0] = (
            global_inst_error[0] * delta_imu[0] * local_inst_error[0].inv()
        ).as_rotvec()
        rotvec_fk[0] = R.from_rotvec(rotvec_mano[0]).as_rotvec()

        for idx in self._fk_seq:
            fa_idx = self._joint_fa[idx]
            pre_rot = R.from_rotvec(rotvec_fk[fa_idx])
            cur_rot = pre_rot * R.from_rotvec(self._delta_rot_fa_rotvec[idx])
            rotvec_mano[idx] = (
                cur_rot.inv() * global_inst_error[idx] * delta_imu[idx]
                * local_inst_error[idx].inv()
            ).as_rotvec()
            rotvec_fk[idx] = (cur_rot * R.from_rotvec(rotvec_mano[idx])).as_rotvec()

        return rotvec_mano

    def get_unprojected_mano_param(self, rotations: R,
                                  map_to_world: bool = False) -> np.ndarray:
        """Installation mapping before legacy projection, for motion refit.

        Non-root rotations use the same anatomical-to-MANO conjugation as
        compose(), without planarization or saved flexion-offset heuristics.
        Wrist/world handling remains the existing mapper's convention.
        """
        if len(rotations) != 16:
            raise ValueError("Expected 16 logical IMU rotations")
        delta = R.from_quat(self._base_quat).inv() * rotations
        anatomy = self._compute_rotvec_mano(delta, self._local_installation_error)
        effective = self._get_effective_local_inst_error(anatomy)
        if not np.allclose(effective, self._local_installation_error):
            anatomy = self._compute_rotvec_mano(delta, effective)
        basis = self._axislayer.TMPL_R_p_a
        pose = R.from_matrix(basis @ R.from_rotvec(anatomy).as_matrix()
                             @ basis.transpose(0, 2, 1)).as_rotvec()
        root = correct_mano_axis_mapping(anatomy[0])
        if map_to_world:
            root = frame_mano_to_world(R.from_rotvec(root)).as_rotvec()
        pose[0] = np.asarray(root, dtype=np.float32)
        return pose

    def get_mano_param(self, rotations: R, ana_repr: bool = False,
                       map_to_world: bool = False,
                       planarize_fingers: bool = True,
                       use_flexion_offset: bool | None = None) -> np.ndarray:
        """Convert 16 IMU rotations to a MANO pose.

        Returns a **numpy** ``(16, 3)`` array (unlike the torch class, which
        returns a tensor) so the lightweight runtime needs no torch.

        :param planarize_fingers: 思路三——把四指 twist/spread 按弯曲角投影到 0。
        :param use_flexion_offset: 思路一——减去 ``compute_finger_flexion_offset``
            实测的横向偏移。``None``（默认）时自动选择：有实测偏移就减去它，
            否则退回 planarize；``True`` 强制用实测偏移；``False`` 禁用。
            实测偏移与 planarize 互斥，避免二次校正。
        """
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
            return np.asarray(rotvec_mano, dtype=np.float32)

        ana_euler = R.from_rotvec(rotvec_mano).as_euler('XYZ').reshape(1, 16, 3)
        rot_dest_input = self._axislayer.compose(
            np.asarray(ana_euler[0], dtype=np.float32))
        rot_dest_input = correct_mano_axis_mapping(rot_dest_input)

        if map_to_world:
            corrected_root = correct_mano_axis_mapping(rotvec_mano[0])
            rot_dest_input[0] = frame_mano_to_world(
                R.from_rotvec(corrected_root)).as_rotvec()
        else:
            rot_dest_input[0] = correct_mano_axis_mapping(rotvec_mano[0])

        return np.asarray(rot_dest_input, dtype=np.float32)

    def __call__(self, rotation: R, ana_repr: bool = False,
                 map_to_world: bool = False,
                 planarize_fingers: bool = True,
                 use_flexion_offset: bool | None = None) -> np.ndarray:
        return self.get_mano_param(rotation, ana_repr, map_to_world,
                                   planarize_fingers, use_flexion_offset)


class ContactConstraintCalibratorNumPy:
    """Numpy port of the runtime path of ``ContactConstraintCalibrator``.

    Only the v5 payload and ``apply()`` are supported (that is what the live
    app and the saved config use).  The offline ``fit()`` solver belongs to the
    calibration GUI and stays torch-side.
    """

    VERSION = 5
    MAX_CORRECTION_DEG = 35.0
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
    # Left-hand gesture confidence is spatial, not a time-domain rate limit.
    LEFT_GESTURE_FINGER_FULL_DEG = 35.0
    LEFT_GESTURE_FINGER_ZERO_DEG = 60.0
    LEFT_GESTURE_THUMB_SCALE_DEG = 20.0
    LEFT_GESTURE_FINGER_SCALE_DEG = 35.0
    LEFT_GESTURE_GAP_SCALE_M = 0.040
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
    # 留下任务空间精修器无法跨越的残余间隙。与 torch 侧一致。
    PER_FINGER_MAX_CORRECTION_DEG = {"index": 45.0, "middle": 45.0,
                                     "little": 45.0, "ring": 45.0}
    # 小指的 IMU 安装误差远大于其余手指(约 42~51°)，映射后的 MANO 姿态噪声也
    # 最大，对指过程中指尖高频抖动明显。对其姿态做 One-Euro 自适应低通以压低
    # 抖动：静止(持握)时按 tau 强平滑、运动(接近)时按速度自适应放宽截止频率以
    # 减小滞后，从而在去抖的同时保住对指精度。低通收敛到真实姿态，稳态精度不变。
    # tau 为静止时间常数(秒)，0 表示不平滑。其余手指沿用全局默认(POSE_SMOOTH_TAU_S)。
    POSE_SMOOTH_TAU_S = 0.0
    PER_FINGER_POSE_SMOOTH_TAU_S = {"little": 0.10}
    # One-Euro 自适应低通参数：beta 为速度系数(越大越跟手、滞后越小)，d_cutoff
    # 为速度自身的低通截止频率(Hz)，用于滤掉噪声速度、避免噪声抬高截止频率。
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

    def __init__(self,
                 anchors: dict[str, np.ndarray | list],
                 corrections: dict[str, np.ndarray | list],
                 hand_category: str = "right",
                 quality_report: dict[str, Any] | None = None,
                 full_weight_deg: float = FULL_WEIGHT_DEG,
                 zero_weight_deg: float = ZERO_WEIGHT_DEG,
                 max_weight_step: float = MAX_WEIGHT_STEP):
        if hand_category not in ("left", "right"):
            raise ValueError(f"invalid MANO hand side: {hand_category!r}")
        if not 0.0 <= float(full_weight_deg) < float(zero_weight_deg):
            raise ValueError("contact activation thresholds must satisfy 0 <= full < zero")
        if not 0.0 < float(max_weight_step) <= 1.0:
            raise ValueError("contact max_weight_step must be in (0, 1]")
        if not anchors or set(anchors) != set(corrections):
            raise ValueError("contact anchors and corrections must have the same non-empty keys")

        self.hand_category = str(hand_category)
        self.full_weight_deg = float(full_weight_deg)
        self.zero_weight_deg = float(zero_weight_deg)
        self.max_weight_step = float(max_weight_step)
        self.anchors: dict[str, np.ndarray] = {}
        self.corrections: dict[str, np.ndarray] = {}
        for name in anchors:
            if name not in self.CONTACT_SPECS:
                raise ValueError(f"unknown fingertip contact: {name!r}")
            anchor = np.asarray(anchors[name], dtype=np.float32).copy()
            correction = np.asarray(corrections[name], dtype=np.float32).copy()
            if anchor.shape != (16, 3) or correction.shape != (16, 3):
                raise ValueError(f"contact {name!r} must contain (16, 3) poses")
            if not bool(np.all(np.isfinite(anchor)) and np.all(np.isfinite(correction))):
                raise ValueError(f"contact {name!r} contains non-finite values")
            max_deg = float(np.rad2deg(np.linalg.norm(correction, axis=1)).max())
            cap_deg = self._max_correction_deg(name)
            if max_deg > cap_deg + 1e-3:
                raise ValueError(
                    f"contact {name!r} correction {max_deg:.1f}° exceeds "
                    f"{cap_deg:.1f}°")
            self.anchors[name] = anchor
            self.corrections[name] = correction
        self.quality_report = dict(quality_report or {})
        self._smoothed_weights: dict[str, float] | None = None
        self._smoothed_thumb_weights: dict[str, float] | None = None
        # 拇指归属锚点的带死区状态，用于抑制对指时/对指后的偶发突跳。
        self._thumb_owner: str | None = None
        self._gesture_fk = None
        self._gesture_shape = None
        self._gesture_anchor_gaps: dict[str, float] = {}
        # 高噪声手指(小指)姿态的 One-Euro 低通状态与上一帧时间戳，用于对指过程抗抖。
        self._smoothed_finger_poses: dict[str, np.ndarray] = {}
        self._smoothed_finger_velocities: dict[str, np.ndarray] = {}
        self._last_pose_timestamp_s: float | None = None

    @classmethod
    def decode(cls, data: dict[str, Any]) -> "ContactConstraintCalibratorNumPy":
        if not isinstance(data, dict):
            raise ValueError("incompatible contact-constraint calibration")
        version = data.get("version")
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

    @staticmethod
    def _axis_angle_to_quaternion(rotvec: np.ndarray) -> np.ndarray:
        """Rotvec -> quaternion, real part last (xyzw), matching torch port."""
        angle = np.linalg.norm(rotvec, axis=-1, keepdims=True)
        half = 0.5 * angle
        small = angle < 1e-7
        scale = np.where(
            small,
            0.5 - np.square(angle) / 48.0,
            np.sin(half) / np.clip(angle, 1e-7, None),
        )
        return np.concatenate((rotvec * scale, np.cos(half)), axis=-1)

    @classmethod
    def _pose_distance_deg(cls, pose: np.ndarray, anchor: np.ndarray,
                           joint_ids: tuple[int, ...]) -> float:
        current_q = cls._axis_angle_to_quaternion(pose[list(joint_ids)])
        anchor_q = cls._axis_angle_to_quaternion(anchor[list(joint_ids)])
        dots = np.sum(current_q * anchor_q, axis=-1)
        angles = 2.0 * np.arccos(np.clip(np.abs(dots), 0.0, 1.0))
        return float(np.rad2deg(np.sqrt(np.mean(np.square(angles)))))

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

    def configure_gesture_geometry(self, hand_model, shape) -> None:
        """Measure each calibrated *uncorrected* gap; FK need not touch yet."""
        if self.hand_category != "left":
            return
        self._gesture_fk = hand_model
        self._gesture_shape = np.asarray(shape, dtype=np.float64).copy()
        for name, anchor in self.anchors.items():
            pose = anchor.copy()
            pose[0] = 0.0
            joints = hand_model.forward(pose, self._gesture_shape).joints
            self._gesture_anchor_gaps[name] = float(np.linalg.norm(
                joints[self.THUMB_TIP_ID] - joints[self.CONTACT_SPECS[name]["tip_id"]]))

    @staticmethod
    def _gesture_pose_distance_deg(pose, anchor, ids) -> float:
        # Relative rotations avoid the float32 acos noise floor (~0.03 deg)
        # which otherwise prevents an exact calibration anchor getting weight 1.
        delta = (R.from_rotvec(np.asarray(pose)[list(ids)])
                 * R.from_rotvec(np.asarray(anchor)[list(ids)]).inv()).magnitude()
        return float(np.rad2deg(np.sqrt(np.mean(delta * delta))))

    @staticmethod
    def _gesture_gate(value: float, full: float, zero: float) -> float:
        x = float(np.clip((zero - value) / (zero - full), 0.0, 1.0))
        return x * x * (3.0 - 2.0 * x)

    def _left_gesture_thumb_weights(self, pose, distances, thumb_distances):
        """Continuous calibrated pair blend, without hard owner switches.

        Use both participating fingers plus excess gap relative to the raw
        calibration anchor. This permits the calibrated FK mismatch while
        rejecting an unrelated open finger. Root rotation is immaterial.
        """
        joints = None
        if self._gesture_fk is not None:
            measurement = pose.copy()
            measurement[0] = 0.0
            joints = self._gesture_fk.forward(measurement, self._gesture_shape).joints
        scores, confidence = {}, {}
        for name in self.anchors:
            excess = 0.0
            if joints is not None:
                gap = float(np.linalg.norm(joints[self.THUMB_TIP_ID]
                    - joints[self.CONTACT_SPECS[name]["tip_id"]]))
                excess = max(0.0, gap - self._gesture_anchor_gaps[name])
            scores[name] = ((thumb_distances[name] / self.LEFT_GESTURE_THUMB_SCALE_DEG) ** 2
                            + (distances[name] / self.LEFT_GESTURE_FINGER_SCALE_DEG) ** 2
                            + (excess / self.LEFT_GESTURE_GAP_SCALE_M) ** 2)
            confidence[name] = (
                self._activation_weight(thumb_distances[name], name)
                * self._gesture_gate(distances[name], self.LEFT_GESTURE_FINGER_FULL_DEG,
                                     self.LEFT_GESTURE_FINGER_ZERO_DEG))
        # Inverse-distance interpolation reproduces a calibrated anchor exactly
        # and blends ambiguous pairs continuously. Scaling by the best score
        # avoids large inverse values around an exact match.
        best = max(min(scores.values()), 1e-12)
        weights = {name: confidence[name] * (best / max(score, 1e-12)) ** 0.5
                   for name, score in scores.items()}
        total = sum(weights.values())
        strength = max(confidence.values())
        if total <= 1e-12:
            return {name: 0.0 for name in self.anchors}
        return {name: strength * weight / total for name, weight in weights.items()}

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
    def _one_euro_smoothing(dt: float, cutoff: float | np.ndarray) -> np.ndarray:
        """Smoothing factor of a first-order low-pass at ``cutoff`` Hz."""
        r = 2.0 * np.pi * np.asarray(cutoff, dtype=np.float64) * dt
        return r / (r + 1.0)

    def _smooth_finger_pose(self, pose: np.ndarray,
                            timestamp_s: float | None) -> np.ndarray:
        """One-Euro adaptive low-pass of fingers flagged for anti-jitter smoothing.

        Only fingers with a non-zero ``PER_FINGER_POSE_SMOOTH_TAU_S`` entry are
        touched.  The cutoff rises with the filtered velocity, so a moving
        finger tracks its target closely (small lag -> precision) while a
        stationary finger is smoothed hard (jitter suppressed).  The low-pass
        converges to the true pose, so steady-state precision is unchanged.
        """
        if not self.PER_FINGER_POSE_SMOOTH_TAU_S:
            return pose
        dt = self._pose_smoothing_dt(timestamp_s)
        out = pose.copy()
        alpha_d = float(self._one_euro_smoothing(
            dt, self.POSE_SMOOTH_D_CUTOFF_HZ))
        for name, tau in self.PER_FINGER_POSE_SMOOTH_TAU_S.items():
            if tau <= 0.0 or name not in self.CONTACT_SPECS:
                continue
            ids = self.CONTACT_SPECS[name]["pose_joint_ids"]
            current = pose[list(ids)]
            prev = self._smoothed_finger_poses.get(name)
            if prev is None:
                self._smoothed_finger_poses[name] = current.copy()
                self._smoothed_finger_velocities[name] = np.zeros_like(current)
                continue
            velocity = (current - prev) / dt
            vel_hat = self._smoothed_finger_velocities[name]
            vel_hat = alpha_d * velocity + (1.0 - alpha_d) * vel_hat
            min_cutoff = 1.0 / (2.0 * np.pi * tau)
            cutoff = min_cutoff + self.POSE_SMOOTH_BETA * np.abs(vel_hat)
            alpha = self._one_euro_smoothing(dt, cutoff)
            smoothed = prev + alpha * (current - prev)
            self._smoothed_finger_poses[name] = smoothed
            self._smoothed_finger_velocities[name] = vel_hat
            out[list(ids)] = smoothed
        return out

    def apply(self, pose: np.ndarray,
              timestamp_s: float | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        """Apply at most one contact correction to a mapped MANO pose."""
        pose = np.asarray(pose, dtype=np.float32).reshape(16, 3)
        if not bool(np.all(np.isfinite(pose))):
            raise ValueError(f"MANO pose must be a finite (16, 3) array, got {pose.shape}")
        pose = self._smooth_finger_pose(pose, timestamp_s)

        names = tuple(self.anchors)
        distances: dict[str, float] = {}
        thumb_distances: dict[str, float] = {}
        distance = (self._gesture_pose_distance_deg if self.hand_category == "left"
                    else self._pose_distance_deg)
        for name in names:
            joint_ids = self.CONTACT_SPECS[name]["pose_joint_ids"]
            distances[name] = distance(
                pose, self.anchors[name], joint_ids)
            thumb_distances[name] = distance(
                pose, self.anchors[name], self.THUMB_POSE_JOINT_IDS)
        nearest = min(distances, key=distances.get)
        target_weights = {
            name: self._activation_weight(distances[name], name)
            for name in names}
        if self.hand_category == "left":
            target_thumb_weights = self._left_gesture_thumb_weights(
                pose, distances, thumb_distances)
            nearest_thumb = max(target_thumb_weights, key=target_thumb_weights.get)
            self._thumb_owner = nearest_thumb  # diagnostic only, never gates the blend
        else:
            nearest_thumb = self._select_thumb_owner(thumb_distances)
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
            if self.hand_category == "left":
                self._smoothed_thumb_weights = dict(target_thumb_weights)
            else:
                for name, target in target_thumb_weights.items():
                    current = self._smoothed_thumb_weights.get(name, 0.0)
                    change = float(np.clip(
                        target - current, -self.max_weight_step, self.max_weight_step))
                    self._smoothed_thumb_weights[name] = float(
                        np.clip(current + change, 0.0, 1.0))

        corrected = pose.copy()
        for name in names:
            weight = self._smoothed_weights[name]
            if weight <= 0.0:
                continue
            target_ids = self.CONTACT_SPECS[name]["pose_joint_ids"]
            corrected[list(target_ids)] += (
                self.corrections[name][list(target_ids)] * weight)

        # 拇指修正按激活权重 *缩放*，而不是除以总权重归一化。归一化会抵消掉
        # 激活权重：当只有一个归属锚点时除数恰等于该权重，于是权重一旦从 0 变成
        # 非零，整个修正(可达 MAX_CORRECTION_DEG)就在这一帧一次性加上——拇指在
        # 跨过激活窗口(例如从握拳中伸出)的瞬间突跳一下，即用户看到的"卡一下"。
        # 改为直接累加加权修正，让 max_weight_step 的每帧限速真正起到淡入/淡出
        # 作用；锚点切换时两根锚点的加权修正自然交叉淡化，无需归一化。
        thumb_delta = np.zeros_like(corrected[list(self.THUMB_POSE_JOINT_IDS)])
        for name in names:
            weight = self._smoothed_thumb_weights[name]
            if weight <= 0.0:
                continue
            thumb_delta += self.corrections[name][list(self.THUMB_POSE_JOINT_IDS)] * weight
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
            "thumb_similarity_deg": thumb_distances[nearest_thumb],
        }


class FingertipContactRefiner:
    """Task-space contact controller: drive the fingertip onto the thumb tip.

    ``ContactConstraintCalibratorNumPy.apply`` is an *open-loop* correction: a
    fixed per-anchor offset, exact only at that captured pose and scaled by a
    distance-derived weight.  That coupling is the root of the jitter/precision
    dilemma — a fast weight tracks the noisy distance (jitter) while a slow
    weight lags (imprecision), and any pose offset away from the anchor leaves a
    residual gap no weight value can remove.

    This refiner decouples the two concerns and runs as a *closed loop in task
    space* on top of the coarse correction.  A hysteresis contact state gates a
    Jacobian-based joint adjustment that closes the *actual* fingertip-thumb gap,
    so precision no longer depends on pose offset or on the anti-jitter smoothing
    lag.  All four fingers named in ``REFINE_FINGERS`` get this closed-loop
    refinement, so each fingertip is pulled precisely onto the thumb during its
    own contact/grasp.
    """

    REFINE_FINGERS = ("index", "middle", "ring", "little")
    ENTER_GAP_M = 0.012      # gap below which the finger is "in contact"
    EXIT_GAP_M = 0.030       # gap above which it is clearly released (hysteresis)
    JACOBIAN_EPS = 1e-2      # finite-difference step (rad) for the tip Jacobian
    DAMP = 1e-6              # damped-least-squares regularizer on J J^T
    # The task-space adjustment is a persistent offset low-passed toward the gap,
    # NOT a per-frame deadbeat: dq += alpha * (pinv@gap - dq).  A low alpha makes
    # dq track only the slow bias (contact gap) and ignore frame-to-frame IMU
    # noise, so precision improves without adding jitter.  旧值 0.15 收敛太慢
    # (时间常数 ~6.7 帧)，是"对指后要等一会才贴住"的第二个来源；提到 0.30(时间
    # 常数 ~3.3 帧)让贴指更干脆，仍低于 IMU 抖动频带，不会把抖动带回来。
    # MAX_DQ_MAG_RAD 是对 *总* dq 的硬上限，远高于小指实际需要的 ~0.08-0.15 rad。
    DQ_ALPHA = 0.30
    MAX_DQ_MAG_RAD = 0.25

    def __init__(self, hand_model, contact_calibrator, shape):
        self._fk = hand_model
        self._shape = np.asarray(shape, dtype=np.float64).reshape(10)
        self._thumb_tip = int(contact_calibrator.THUMB_TIP_ID)
        self._pinv: dict[str, np.ndarray] = {}
        self._ids: dict[str, tuple[int, ...]] = {}
        self._tip_ids: dict[str, int] = {}
        for name in self.REFINE_FINGERS:
            if name not in contact_calibrator.anchors:
                continue
            spec = contact_calibrator.CONTACT_SPECS[name]
            ids = tuple(int(j) for j in spec["pose_joint_ids"])
            tip_id = int(spec["tip_id"])
            # Linearise at the *coarse-corrected* contact pose, not the raw
            # anchor: the coarse correction already bends the finger toward the
            # thumb, so the refiner's operating point is ``anchor + correction``.
            # A Jacobian taken at the raw anchor underestimates the tip motion and
            # leaves a large residual (e.g. 1.6mm -> 0.96mm instead of -> 0.03mm).
            op_pose = np.asarray(
                contact_calibrator.anchors[name], dtype=np.float64).copy()
            op_pose += np.asarray(
                contact_calibrator.corrections[name], dtype=np.float64)
            jac = self._tip_jacobian(op_pose, ids, tip_id)
            self._pinv[name] = self._damped_pinv(jac)
            self._ids[name] = ids
            self._tip_ids[name] = tip_id
        self._in_contact = {name: False for name in self._pinv}
        self._dq: dict[str, np.ndarray] = {
            name: np.zeros((len(ids), 3), dtype=np.float64)
            for name, ids in self._ids.items()
        }

    def _tip(self, pose: np.ndarray, tip_id: int) -> np.ndarray:
        return np.asarray(
            self._fk.forward(pose, self._shape).joints[tip_id], dtype=np.float64)

    def _tip_jacobian(self, anchor: np.ndarray, ids: tuple[int, ...],
                      tip_id: int) -> np.ndarray:
        """Finite-difference Jacobian d(tip)/d(rotvec) at the anchor (3, 3*N)."""
        base = self._tip(anchor, tip_id)
        jac = np.zeros((3, 3 * len(ids)), dtype=np.float64)
        col = 0
        for j in ids:
            for c in range(3):
                pert = np.asarray(anchor, dtype=np.float64).copy()
                pert[j, c] += self.JACOBIAN_EPS
                jac[:, col] = (self._tip(pert, tip_id) - base) / self.JACOBIAN_EPS
                col += 1
        return jac

    @staticmethod
    def _damped_pinv(jac: np.ndarray) -> np.ndarray:
        """Damped least-squares pseudoinverse: J^T (J J^T + lam I)^-1."""
        jjt = jac @ jac.T
        lam = FingertipContactRefiner.DAMP * float(np.trace(jjt) / 3.0)
        return jac.T @ np.linalg.inv(jjt + lam * np.eye(3))

    def refine(self, pose: np.ndarray, joints: np.ndarray) -> tuple[np.ndarray, bool]:
        """Return ``(refined_pose, changed)``.

        ``joints`` is the FK of ``pose`` (the same frame as ``pose``).  The
        adjustment is gated by a hysteresis contact state and slewed per frame,
        so the fingertip is pulled onto the thumb only while genuinely in
        contact, without re-introducing jitter.  ``changed`` is False when the
        pose is returned untouched (caller may skip a re-FK).
        """
        if not self._pinv:
            return pose, False
        out = np.asarray(pose, dtype=np.float64).copy()
        thumb = np.asarray(joints[self._thumb_tip], dtype=np.float64)
        changed = False
        for name, pinv in self._pinv.items():
            ids = self._ids[name]
            gap = thumb - np.asarray(joints[self._tip_ids[name]], dtype=np.float64)
            dist = float(np.linalg.norm(gap))
            if self._in_contact[name]:
                if dist > self.EXIT_GAP_M:
                    self._in_contact[name] = False
            elif dist < self.ENTER_GAP_M:
                self._in_contact[name] = True
            target = (pinv @ gap).reshape(len(ids), 3) if self._in_contact[name] \
                else np.zeros((len(ids), 3), dtype=np.float64)
            self._dq[name] += self.DQ_ALPHA * (target - self._dq[name])
            mag = float(np.linalg.norm(self._dq[name]))
            if mag > self.MAX_DQ_MAG_RAD:
                self._dq[name] *= self.MAX_DQ_MAG_RAD / mag
            if mag > 1e-9:
                out[list(ids)] += self._dq[name]
                changed = True
        return out, changed
