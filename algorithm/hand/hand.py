"""Hand state machine for the STM32 USB CDC transport.

The receiver normalizes its input into :class:`ImuMsg`, feeding the
calibration and MANO pipeline.
"""

import copy
import threading
from uuid import uuid4

import numpy as np
import torch
from loguru import logger
from pydantic import BaseModel
from statemachine import StateMachine, State
from scipy.spatial.transform import Rotation as R

from common.constants import trivial_mano_pose, trivial_mano_tensor, trivial_position, \
    mano_model_pose_0
from common.datamodels import MoCapHandConfig
from common.enums import MoCapHandStateEnum, MoCapCalibrateRootType, \
    MoCapCalibrateInstallationType, MoCapCalibrateShapeType, MoCapCalibrateWristType, \
    MoCapHandIDEnum, MoCapCalibrateShapeKeyPointType, MoCapCalibrateFistType
from algorithm.hand.calibration import ContactConstraintCalibrator, Raw2MANOCalibrator, \
    CalibrationQuatSet, WristPoseCalibrator, point_match, keypoints_verts_ids, \
    CalibrationQualityError, RIGHT_YAW_CAPTURE_DIRECTION
from algorithm.hand_usb_receiver import EXPECTED_IMU_IDS, hand_usb_receiver
from algorithm.hand_model import ManoState
from common.ring_buffer import RingBuffer
from algorithm.hand.pressure_stream import UsbPressureSensorStream
from algorithm.utils import \
    get_optimized_shape_params_from_keypoints, get_average_rotation
from algorithm.dataflow import get_averaged_hand_pose_input, get_seq_hand_pose_input, \
    get_averaged_tracker_position_input, get_averaged_tracker_rotation_input

# 腕部/关键点标定入口依赖 mocap 模块,该模块已随 SDK 清理移除(可从旧 SDK 恢复)。
# 标定 GUI/CLI 不调用这两个入口(update_shape_keypoint_calibrator / update_wrist_calibrator),
# 此处守卫仅在 mocap 恢复时才有值,避免 import 失败。
try:
    from algorithm.modules.mocap import MoCap
except ImportError:
    MoCap = None


class _ContactComputeError(Exception):
    def __init__(self, message, retry_steps):
        super().__init__(message)
        self.user_message = message
        self.retry_steps = tuple(retry_steps)


class HandStateMachineFlags(BaseModel):
    compute_mano: bool = False
    shutdown: bool = False


def _robust_average_mano_pose(poses: list[torch.Tensor]) -> tuple[torch.Tensor, dict]:
    """Average a static MANO capture on SO(3), rejecting isolated IMU jitter."""
    if not poses:
        raise CalibrationQualityError("The contact pose has no usable frames")
    values = torch.stack([torch.as_tensor(p, dtype=torch.float32) for p in poses])
    if values.ndim != 3 or tuple(values.shape[1:]) != (16, 3):
        raise CalibrationQualityError(f"Invalid contact pose shape: {tuple(values.shape)}")
    array = values.detach().cpu().numpy()
    averaged = np.zeros((16, 3), dtype=np.float32)
    rejected_counts = []
    p95_deviation_deg = []
    for joint_id in range(16):
        rotations = R.from_rotvec(array[:, joint_id])
        initial = rotations.mean()
        deviation = (rotations * initial.inv()).magnitude()
        median = float(np.median(deviation))
        mad = float(np.median(np.abs(deviation - median)))
        threshold = max(np.radians(3.0), median + 3.0 * 1.4826 * mad)
        inlier_mask = deviation <= threshold
        if int(np.count_nonzero(inlier_mask)) < max(3, len(rotations) // 2):
            raise CalibrationQualityError(
                f"IMU {joint_id} moved too much during contact capture; "
                "hold the contact still and recapture")
        averaged[joint_id] = rotations[inlier_mask].mean().as_rotvec()
        rejected_counts.append(int(len(rotations) - np.count_nonzero(inlier_mask)))
        p95_deviation_deg.append(float(np.degrees(np.percentile(deviation[inlier_mask], 95))))
    return torch.from_numpy(averaged), {
        "sample_count": int(values.shape[0]),
        "rejected_joint_samples": int(sum(rejected_counts)),
        "max_joint_p95_deviation_deg": float(max(p95_deviation_deg)),
    }

# ============================================================
# STM32 USB CDC IMU 接收线程
# ============================================================

# ============================================================
# HandStateMachine
# ============================================================

class HandStateMachine(StateMachine):
    unconnected = State(MoCapHandStateEnum.UNCONNECTED, initial=True)
    connected = State(MoCapHandStateEnum.CONNECTED)
    exited = State(MoCapHandStateEnum.EXITED, final=True)

    connect = (
        unconnected.to(exited, cond="hand_shutdown_requested")
        | unconnected.to(connected, cond="ws_client_connected")
        | unconnected.to(unconnected, unless=["ws_client_connected"])
    )

    spin = (
        connected.to(exited, cond="hand_shutdown_requested")
        | connected.to(connected, cond="ws_client_connected")
        | connected.to(unconnected, unless=["ws_client_connected"])
    )

    loop = connect | spin

    def ws_client_connected(self):
        if self.current_state.value == self.connected.value:
            return self._thread is not None and self._thread.is_alive()
        else:
            # unconnected 状态下，_ws_connected 标志表示 WebSocket 连接尝试成功
            return getattr(self, '_ws_connected', False)

    def hand_shutdown_requested(self):
        return self._flags.shutdown

    def __init__(self, config: MoCapHandConfig | None = None, mano_state: ManoState | None = None):
        config = config or MoCapHandConfig(fps=100)
        mano_state = mano_state or ManoState()

        self._buffer = RingBuffer(size=1024, fps=config.fps)
        self._usb_pressure_sensor = (
            UsbPressureSensorStream(fps=config.fps or 80)
            if config.transport == "usb_cdc" else None
        )
        self._thread: threading.Thread | None = None
        self._kill_switch: threading.Event = threading.Event()
        self._missing_imu_ids: list[str] = []
        self._firmware_version: str | None = None
        # Historical name retained because the state-machine guard uses it;
        # for USB it means the receiver thread is allowed to start.
        self._ws_connected: bool = False

        # 存储配置和 mano 状态
        self._hand_config = config
        self._mano_state = mano_state
        # 四指握拳标定（思路一）：临时保存采集到的握拳位姿，CALC 时求解偏移。
        self._fist_pose = None
        self._fist_capture_xyzw = None
        self._fist_capture_dependency = None
        self._pending_adduct = None
        self.include_parallel_adduct = True
        self._installation_open_xyzw = None
        self._shared_level_xyzw = None
        self._calibration_workflow = "simplified"
        self._include_return_open = False
        self._calibration_diagnostics_state = {"sink": None}

        # 读取已保存的标定参数。2.1 的每一层都携带依赖标识；任意上游
        # 不兼容时下游一并拒绝，避免把不同代次的参数拼到一起。
        if self._hand_config.param_inst_calib is not None:
            try:
                calibrator = Raw2MANOCalibrator.decode(
                    self._hand_config.param_inst_calib,
                    expected_side=self._mano_state.hand_id,
                    expected_hardware_id=self._hand_config.calibration_hardware_id,
                )
                self._mano_state.set_calibrator(calibrator)
                self._hand_config.param_inst_calib = calibrator.encode()
                self._set_calibration_status(
                    True, "Loaded a compatible 2.1 root/installation calibration")
            except Exception as exc:
                logger.error(f"saved installation calibration rejected: {exc}")
                self._hand_config.param_inst_calib = None
                self._hand_config.param_shape_calib = None
                self._hand_config.param_wrist_calib = None
                self._set_calibration_status(
                    False, f"Saved calibration is incompatible; recalibration is required: {exc}")
        if self._hand_config.param_shape_calib is not None:
            try:
                payload = self._hand_config.param_shape_calib
                calibrator = self._mano_state.get_calibrator()
                if not isinstance(payload, dict) or calibrator is None:
                    raise ValueError("legacy or orphaned shape calibration")
                if payload.get("depends_on") != calibrator.dependency_token:
                    raise ValueError("shape calibration belongs to a different root/installation calibration")
                mode = payload.get("mode")
                if mode == "contact_constraints_v1":
                    contact_calibrator = ContactConstraintCalibrator.decode(
                        payload.get("contact_calibrator", {}),
                        shape_params=payload.get("params"),
                    )
                    if contact_calibrator.hand_category != self._mano_state.hand_id.value:
                        raise ValueError("contact calibration belongs to the other hand")
                    # Persist automatic v1→v2 repair immediately.  The saved
                    # real anchors are sufficient; users need not recapture.
                    payload["contact_calibrator"] = contact_calibrator.encode()
                    payload["quality_report"] = contact_calibrator.quality_report
                elif mode == "shape_keypoints_v1":
                    contact_calibrator = None
                else:
                    raise ValueError("legacy shape-only calibration; fingertip contacts must be recaptured")
                shape_params = torch.tensor(
                    payload.get("params"), dtype=torch.float32,
                    device=self._mano_state.compute_device)
                self._mano_state.set_shape_params(shape_params)
                self._mano_state.set_contact_calibrator(contact_calibrator)
                self._mano_state.shape_calibration_id = str(payload["shape_calibration_id"])
            except Exception as exc:
                logger.error(f"invalid saved shape calibration: {exc}")
                self._hand_config.param_shape_calib = None
                self._hand_config.param_wrist_calib = None
        if self._hand_config.param_wrist_calib:
            try:
                payload = self._hand_config.param_wrist_calib
                calibrator = self._mano_state.get_calibrator()
                expected_shape = self._mano_state.shape_calibration_id or "neutral-shape"
                if not isinstance(payload, dict) or "calibrator" not in payload:
                    raise ValueError("legacy wrist calibration")
                if calibrator is None or payload.get("depends_on_pose") != calibrator.dependency_token:
                    raise ValueError("wrist calibration belongs to a different pose calibration")
                if payload.get("depends_on_shape") != expected_shape:
                    raise ValueError("wrist calibration belongs to a different hand shape")
                self._mano_state.wrist_calibrator = WristPoseCalibrator.decode(payload["calibrator"])
            except Exception as exc:
                logger.error(f"invalid saved wrist calibration: {exc}")
                self._hand_config.param_wrist_calib = None

        self._flags = HandStateMachineFlags()
        super().__init__(allow_event_without_transition=True)

    # ============================================================
    # 属性
    # ============================================================

    @property
    def buffer(self) -> RingBuffer:
        return self._buffer

    @property
    def fps(self) -> int:
        return self._hand_config.fps

    @property
    def mano_state(self):
        return self._mano_state

    @property
    def usb_pressure_sensor(self) -> UsbPressureSensorStream | None:
        return self._usb_pressure_sensor

    @property
    def hand_id(self):
        return self._mano_state.hand_id

    @property
    def missing_imu_ids(self) -> list[str]:
        return self._missing_imu_ids.copy()

    @property
    def firmware_version(self) -> str | None:
        """Firmware version reported by the latest valid USB frame."""
        return self._firmware_version

    def _update_missing_imu_ids(self, missing_imu_ids: list[str]):
        self._missing_imu_ids = missing_imu_ids.copy()

    def _update_firmware_version(self, firmware_version: str):
        self._firmware_version = str(firmware_version)

    def _set_calibration_status(self, ok: bool, message: str, *, retry_steps=()):
        with self._mano_state.calibration_lock:
            self._mano_state.last_calibration_ok = bool(ok)
            self._mano_state.last_calibration_message = str(message)
            self._mano_state.last_calibration_retry_steps = tuple(retry_steps) if not ok else ()
            self._mano_state.calibration_result_revision += 1
        (logger.info if ok else logger.error)(message)

    def set_calibration_diagnostic_sink(self, sink):
        if sink is not None and not callable(sink):
            raise ValueError("diagnostic sink must be callable or None")
        if not hasattr(self, "_calibration_diagnostics_state"):
            self._calibration_diagnostics_state = {"sink": None}
        self._calibration_diagnostics_state["sink"] = sink

    # ============================================================
    # 标定缓存重置
    # ============================================================

    def _reset_installation_calibration_cache(self, reset_calibrator: bool = True):
        self._fist_pose = None
        self._fist_capture_xyzw = None
        self._fist_capture_dependency = None
        self._pending_adduct = None
        self._installation_open_xyzw = None
        self._mano_state.calib_inst_pose_0 = trivial_mano_pose
        self._mano_state.calib_inst_pose_2 = trivial_mano_pose
        self._mano_state.calib_inst_pose_3 = trivial_mano_pose
        self._mano_state.calib_inst_mano_pose_0 = trivial_mano_tensor
        self._mano_state.calib_inst_mano_pose_2 = trivial_mano_tensor
        self._mano_state.calib_inst_mano_pose_3 = trivial_mano_tensor
        self._mano_state.calib_inst_pose_ready = [False, False, False, False]
        if reset_calibrator and self._mano_state.get_calibrator():
            candidate = self._mano_state.get_calibrator().clone()
            candidate.reset_local_inst_error()
            candidate._finger_flexion_offset = np.zeros((16, 3), dtype=float)
            self._mano_state.set_calibrator(candidate)

    def _reset_shape_calibration_cache(self):
        self._fist_pose = None
        self._fist_capture_xyzw = None
        self._fist_capture_dependency = None
        self._pending_adduct = None
        self._mano_state.calib_shape_index.clear()
        self._mano_state.calib_shape_middle.clear()
        self._mano_state.calib_shape_ring.clear()
        self._mano_state.calib_shape_little.clear()
        self._mano_state.calib_shape_keypoints = np.zeros(
            shape=(len(MoCapCalibrateShapeKeyPointType), 3)
        )
        self._mano_state.calib_shape_keypoint_ready = [False] * 22
        self._mano_state.shape_params_cpt.zero_()
        self._mano_state.set_contact_calibrator(None)
        self._mano_state.shape_calibration_id = None

    def _reset_wrist_calibration_cache(self):
        self._mano_state.calib_wrist_thumb_tip_pos = trivial_position.copy()
        self._mano_state.calib_wrist_index_tip_pos = trivial_position.copy()
        self._mano_state.calib_wrist_middle_tip_pos = trivial_position.copy()
        self._mano_state.calib_wrist_ring_tip_pos = trivial_position.copy()
        self._mano_state.calib_wrist_little_tip_pos = trivial_position.copy()
        self._mano_state.calib_wrist_pose_ready = [False] * 5
        self._mano_state.wrist_calibrator = None
        self._hand_config.param_wrist_calib = None

    def _invalidate_shape_and_wrist(self):
        self._reset_shape_calibration_cache()
        self._hand_config.param_shape_calib = None
        self._reset_wrist_calibration_cache()

    def _invalidate_fine_calibration_result(self):
        """Discard derived results without discarding other current captures."""
        with self._mano_state.calibration_lock:
            if not self._fist_capture_is_current():
                self._fist_pose = None
                self._fist_capture_xyzw = None
                self._fist_capture_dependency = None
            self._mano_state.shape_params_cpt.zero_()
            self._mano_state.set_contact_calibrator(None)
            self._mano_state.shape_calibration_id = None
            self._hand_config.param_shape_calib = None
            self._reset_wrist_calibration_cache()

    def _fist_capture_is_current(self):
        cal = self._mano_state.get_calibrator()
        if (cal is None or getattr(self, "_fist_pose", None) is None
                or getattr(self, "_fist_capture_dependency", None) != cal.dependency_token):
            return False
        try:
            samples = np.asarray(self._fist_capture_xyzw, dtype=float)
            return (samples.ndim == 3 and samples.shape[1:] == (16, 4) and len(samples) >= 3
                    and bool(np.isfinite(samples).all())
                    and bool(np.all(np.linalg.norm(samples, axis=-1) > 1e-8)))
        except (TypeError, ValueError, AttributeError):
            return False

    def recompute_calibration(self):
        """One repair solve: reuse measured contacts/fist, never acquire data."""
        cal = self._mano_state.get_calibrator()
        if cal is None:
            self.update_root_calibrator(MoCapCalibrateRootType.CALC)
            if not self._mano_state.last_calibration_ok:
                return
            cal = self._mano_state.get_calibrator()
        if not cal.local_inst_calibrated:
            self.update_installation_calibrator(MoCapCalibrateInstallationType.CALC)
            if not self._mano_state.last_calibration_ok:
                return
        self.update_shape_calibrator(MoCapCalibrateShapeType.CALC)
        if not self._mano_state.last_calibration_ok:
            return
        if not self._fist_capture_is_current():
            self._set_calibration_status(
                False, "对指已计算；请采集本次安装的握拳姿势。 / "
                       "Contacts computed; capture the fist for this installation.",
                retry_steps=("fist_capture",))

    def _primary_retry_steps(self):
        if self.calibration_workflow == "simplified":
            return ("root_level", "root_up", "root_compute")
        return ("root_level", "root_up", "root_down", "root_roll", "root_yaw",
                "root_compute", "installation_open", "installation_compute")

    def _invalidate_return_open_validation(self, *, clear_fist_samples: bool = False):
        """Revoke acceptance before a retry without discarding the fitted profile."""
        with self._mano_state.calibration_lock:
            payload = self._hand_config.param_shape_calib
            if not isinstance(payload, dict):
                return
            candidate = copy.deepcopy(payload)
            profile = candidate.get("sensor_motion_refit")
            quality = profile.get("quality") if isinstance(profile, dict) else None
            if isinstance(quality, dict):
                quality.pop("return_open_validation", None)
            samples = candidate.get("motion_refit_samples")
            if isinstance(samples, dict):
                samples.pop("return_open_xyzw", None)
                if clear_fist_samples:
                    samples.pop("fist_xyzw", None)
            self._hand_config.param_shape_calib = candidate

    def _invalidate_root_dependents(self):
        """A root retry must never retain a previous installed generation."""
        self._mano_state.set_calibrator(None)
        self._hand_config.param_inst_calib = None
        self._reset_installation_calibration_cache(reset_calibrator=False)
        self._invalidate_shape_and_wrist()

    @property
    def calibration_workflow(self) -> str:
        return getattr(self, "_calibration_workflow", "full")

    def set_calibration_workflow(self, mode: str, *, include_return_open: bool = False):
        """Choose a new calibration attempt; never reinterpret a saved mapper."""
        if mode not in ("full", "simplified"):
            raise ValueError("calibration workflow must be full or simplified")
        include_return_open = bool(include_return_open)
        changed = (mode != self.calibration_workflow
                   or include_return_open != getattr(self, "_include_return_open", False))
        self._calibration_workflow = mode
        self._include_return_open = include_return_open
        if changed:
            self.update_root_calibrator(MoCapCalibrateRootType.RESET)

    def _compute_simplified_primary(self):
        """Fit root and installation from this attempt's real Level/Up captures."""
        from common.calibration_root import ROOT_METHOD_SIMPLIFIED
        from algorithm.motion_refit_calibration import validate_root_motion_quality
        ready = self._mano_state.calib_root_pose_ready
        if not all(ready.get(key) for key in ("horizontal", "vertical_up")):
            raise CalibrationQualityError("Capture the shared open/level pose and fingertips up first")
        samples = np.asarray(getattr(self, "_shared_level_xyzw", None), dtype=float)
        if (samples.shape != (30, 16, 4) or not np.isfinite(samples).all()
                or np.any(np.linalg.norm(samples, axis=-1) < 1e-8)):
            raise CalibrationQualityError("Shared full-hand level capture is missing; recapture level")
        neutral = get_average_rotation([R.from_quat(frame) for frame in samples])
        if np.max((neutral.inv() * self._mano_state.calib_root_horizontal_pose).magnitude()) > 1e-7:
            raise CalibrationQualityError("Shared level capture belongs to another root reference")
        candidate = Raw2MANOCalibrator(
            CalibrationQuatSet(
                base_pose=neutral.as_quat(),
                z_rot_pose_1=self._mano_state.calib_root_vertical_up_pose.as_quat()),
            side=self._mano_state.hand_id,
            hardware_id=self._hand_config.calibration_hardware_id,
            root_method=ROOT_METHOD_SIMPLIFIED,
        )
        validate_root_motion_quality(candidate.quality_report)
        local = candidate.estimate_local_inst_error(
            neutral.as_quat()[None], np.asarray(mano_model_pose_0).reshape(1, 16, 3))
        candidate.set_local_inst_error(local)
        candidate.clear_dynamic_inst_errors()
        candidate.quality_report["installation"] = {
            "mode": "static_pose_0_only", "dynamic_correction": {},
            "pose_dependent_mode": "contact_fine_calibration_only",
            "capture_source": "shared-root-level", "captured_frame_count": len(samples),
        }
        # Preflight uses the real neutral, but the mapper is not published until
        # both heavy/lite reconstruction and all derived values are ready.
        self._mano_state.calib_inst_pose_0 = neutral
        self._mano_state.calib_inst_pose_ready[0] = True
        try:
            self.validate_primary_calibration(candidate)
            mapped = candidate.get_mano_param(neutral)
            encoded = candidate.encode()
        except Exception:
            self._reset_installation_calibration_cache(reset_calibrator=False)
            raise
        with self._mano_state.calibration_lock:
            self._installation_open_xyzw = samples.copy()
            self._mano_state.calib_inst_mano_pose_0 = mapped
            self._mano_state.set_calibrator(candidate)
            self._hand_config.param_inst_calib = encoded
        self._set_calibration_status(
            True, "简化根与安装计算完成；使用世界竖直先验，尚未独立多轴验证。 / "
                  "Simplified root and installation computed with a world-vertical prior; "
                  "independent multi-axis verification was not performed.")

    def validate_primary_calibration(self, candidate=None) -> None:
        """Validate the installed mapper on the actual open capture before contacts."""
        from algorithm.motion_refit_calibration import (
            Raw2MANOCalibratorNumPy, _capture_array, native_poses,
            validate_root_motion_quality,
        )
        from common.i18n import L
        cal = candidate if candidate is not None else self._mano_state.get_calibrator()
        try:
            if (cal is None or not cal.local_inst_calibrated
                    or not cal.root_calibration_id or not cal.installation_calibration_id
                    or not self._mano_state.calib_inst_pose_ready[0]):
                raise ValueError("root or installation generation is missing")
            validate_root_motion_quality(cal.quality_report)
            q = _capture_array(self._mano_state.calib_inst_pose_0.as_quat(),
                               "installation open", 1, allow_mean=True)
            mapped = torch.as_tensor(cal.get_mano_param(self._mano_state.calib_inst_pose_0))
            if tuple(mapped.shape) != (16, 3) or not bool(torch.isfinite(mapped).all()):
                raise ValueError("hand mapper produced invalid open pose")
            lite = Raw2MANOCalibratorNumPy.decode(
                copy.deepcopy(cal.encode()), expected_side=self._mano_state.hand_id,
                expected_hardware_id=self._hand_config.calibration_hardware_id)
            if (not lite.local_inst_calibrated or not lite.installation_calibration_id
                    or lite.dependency_token != cal.dependency_token):
                raise ValueError("serialized installation generation is invalid")
            validate_root_motion_quality(lite.quality_report)
            raw, projected = native_poses(lite, q)
            if (raw.shape != (1, 16, 3) or projected.shape != (1, 16, 3)
                    or not np.isfinite(raw).all() or not np.isfinite(projected).all()):
                raise ValueError("source mapper produced invalid open pose")
        except Exception as exc:
            if self.calibration_workflow == "simplified":
                raise CalibrationQualityError(L(
                    "简化主体标定不可用。请重采五指张开的水平平展和指尖朝上，再计算；也可切换完整标定。",
                    "Simplified primary calibration is invalid. Recapture the open/level hand "
                    "and fingertips up, then compute, or select full calibration."
                ) + f" ({exc})") from exc
            raise CalibrationQualityError(L(
                "主体标定不可用，无法确定单一来源。请依次重采根标定的水平、垂直向上、垂直向下、侧翻（拇指朝上）、水平转动并计算，再重采安装平展并计算，然后重新进行对指。",
                "Primary calibration is invalid; the source cannot be uniquely identified. Recapture root horizontal, vertical up, vertical down, roll (thumb up) and horizontal rotation and compute root; then recapture installation open and compute installation before repeating contacts."
            ) + f" ({exc})") from exc

    def shutdown(self):
        self._flags.shutdown = True

    # ============================================================
    # 标定方法 (保持不变)
    # ============================================================

    def update_root_calibrator(self, trigger_type: MoCapCalibrateRootType):
        logger.debug(f"{trigger_type} root calibration triggered")

        if trigger_type == MoCapCalibrateRootType.RESET:
            self._shared_level_xyzw = None
            self._mano_state.calib_root_horizontal_pose = trivial_mano_pose
            self._mano_state.calib_root_vertical_up_pose = trivial_mano_pose
            self._mano_state.calib_root_vertical_down_pose = trivial_mano_pose
            self._mano_state.calib_root_roll_pose = trivial_mano_pose
            self._mano_state.calib_root_yaw_pose = trivial_mano_pose
            self._mano_state.calib_root_pose_ready = {
                "horizontal": False, "vertical_up": False, "vertical_down": False,
                "roll": False, "yaw": False,
            }
            self._mano_state.pose_params_cpt.zero_()
            self._invalidate_root_dependents()
            self._set_calibration_status(
                True, "Root calibration and all dependent calibration data were cleared")
            return
        elif trigger_type == MoCapCalibrateRootType.CALC:
            self._invalidate_root_dependents()
            try:
                if self.calibration_workflow == "simplified":
                    self._compute_simplified_primary()
                    return
                # Use the guided thumb-up roll when captured. Older flows may
                # omit it; the solver retains its existing optional behavior.
                required_root_poses = (
                    "horizontal", "vertical_up", "vertical_down", "yaw")
                missing = [
                    name for name in required_root_poses
                    if not self._mano_state.calib_root_pose_ready[name]
                ]
                if missing:
                    raise CalibrationQualityError(
                        f"Missing root calibration poses: {', '.join(missing)}")

                quat_set = CalibrationQuatSet(
                    base_pose=self._mano_state.calib_root_horizontal_pose.as_quat(),
                    z_rot_pose_1=self._mano_state.calib_root_vertical_up_pose.as_quat(),
                    z_rot_pose_2=self._mano_state.calib_root_vertical_down_pose.as_quat(),
                    roll_pose=(self._mano_state.calib_root_roll_pose.as_quat()
                               if self._mano_state.calib_root_pose_ready["roll"]
                               else None),
                    yaw_pose=self._mano_state.calib_root_yaw_pose.as_quat(),
                )
                candidate = Raw2MANOCalibrator(
                    quat_set,
                    side=self._mano_state.hand_id,
                    hardware_id=self._hand_config.calibration_hardware_id,
                    enforce_quality=True,
                    # The guided right-hand pose turns left (toward the body
                    # midline).  Pass that capture convention explicitly;
                    # otherwise Raw2MANOCalibrator uses its legacy right-turn
                    # default and interprets the measured yaw axis backwards.
                    yaw_capture=(
                        RIGHT_YAW_CAPTURE_DIRECTION
                        if self._mano_state.hand_id == MoCapHandIDEnum.RIGHT
                        else "right"
                    ),
                )
                from algorithm.motion_refit_calibration import validate_root_motion_quality
                validate_root_motion_quality(candidate.quality_report)
                # Build completely first, then swap one reference.  GUI never
                # observes a half-mutated calibrator.
                self._mano_state.set_calibrator(candidate)
                self._reset_installation_calibration_cache(reset_calibrator=False)
                self._invalidate_shape_and_wrist()
                self._hand_config.param_inst_calib = candidate.encode()
                max_residual = candidate.quality_report["root"]["max_residual_deg"]
                from common.i18n import L
                self._set_calibration_status(
                    True, L(f"根标定通过，手腕轴残差 {max_residual:.1f}°",
                            f"Root calibration passed with wrist axis residual {max_residual:.1f} deg"))
            except Exception as e:
                if self.calibration_workflow == "simplified":
                    self._set_calibration_status(
                        False, f"简化主体计算失败：{e}；请重采水平平展和朝上，或选择完整标定。 / "
                               f"Simplified primary calculation failed: {e}; recapture Level/Up "
                               "or select full calibration.",
                        retry_steps=("root_level", "root_up", "root_compute"))
                    logger.exception(f"simplified primary calculation error: {e}")
                    return
                self._set_calibration_status(False, getattr(e, 'user_message', f"Root calibration was rejected: {e}") +
                    "；无法唯一定位时请重采水平、垂直向上、垂直向下、侧翻（拇指朝上）、水平转动并重新计算 / if the source is uncertain, recapture horizontal, vertical up, vertical down, roll (thumb up) and horizontal rotation and recompute")
                logger.exception(f"root calibration calculation error: {e}")
            return

        root_captures = {
            MoCapCalibrateRootType.HORIZONTAL: ("horizontal", "calib_root_horizontal_pose"),
            MoCapCalibrateRootType.VERTICAL_UP: ("vertical_up", "calib_root_vertical_up_pose"),
            MoCapCalibrateRootType.VERTICAL_DOWN: ("vertical_down", "calib_root_vertical_down_pose"),
            MoCapCalibrateRootType.ROLL: ("roll", "calib_root_roll_pose"),
            MoCapCalibrateRootType.YAW: ("yaw", "calib_root_yaw_pose"),
        }
        if trigger_type not in root_captures:
            logger.error(f"unknown root calibration type: {trigger_type}")
            return
        if (self.calibration_workflow == "simplified"
                and trigger_type not in (MoCapCalibrateRootType.HORIZONTAL,
                                         MoCapCalibrateRootType.VERTICAL_UP)):
            self._set_calibration_status(False, "Select full calibration for additional root poses")
            return
        shared_level = (self.calibration_workflow == "simplified"
                        and trigger_type == MoCapCalibrateRootType.HORIZONTAL)
        if trigger_type == MoCapCalibrateRootType.HORIZONTAL:
            self._shared_level_xyzw = None
            for name in ("vertical_up", "vertical_down", "roll", "yaw"):
                self._mano_state.calib_root_pose_ready[name] = False
                setattr(self._mano_state, f"calib_root_{name}_pose", trivial_mano_pose)
        ready_key, pose_attribute = root_captures[trigger_type]
        self._mano_state.calib_root_pose_ready[ready_key] = False
        setattr(self._mano_state, pose_attribute, trivial_mano_pose)
        self._invalidate_root_dependents()
        try:
            if shared_level:
                sequence = get_seq_hand_pose_input(self._buffer, n=30, timeout=5)
                calibrate_pose = get_average_rotation(sequence)
                self._shared_level_xyzw = np.stack([frame.as_quat() for frame in sequence])
            else:
                calibrate_pose = get_averaged_hand_pose_input(
                    self._buffer, 30, timeout=5, imu_ids=(0,))
        except Exception as exc:
            from common.calibration_workflow import step_id
            self._set_calibration_status(False, f"Root calibration capture failed: {exc}",
                                         retry_steps=(step_id('root', trigger_type),))
            raise
        setattr(self._mano_state, pose_attribute, calibrate_pose)
        self._mano_state.calib_root_pose_ready[ready_key] = True
        self._set_calibration_status(
            True, f"Root pose {trigger_type.value} was captured and passed the motion check")

    def update_installation_calibrator(self, trigger_type: MoCapCalibrateInstallationType):
        logger.debug(f"{trigger_type} installation calibration triggered")
        self._invalidate_shape_and_wrist()
        self._fist_pose = None
        self._fist_capture_xyzw = None
        calibrator = self.mano_state.get_calibrator()
        if not calibrator:
            self._set_calibration_status(False, "Complete root calibration first")
            return

        if trigger_type == MoCapCalibrateInstallationType.RESET:
            self._reset_installation_calibration_cache()
            self._invalidate_shape_and_wrist()
            calibrator = self._mano_state.get_calibrator()
            self._hand_config.param_inst_calib = calibrator.encode()
            self._set_calibration_status(
                True, "Installation calibration was cleared; shape and wrist data were invalidated")
            return
        elif trigger_type == MoCapCalibrateInstallationType.CALC:
            # Preserve the captured open pose while invalidating the old
            # installed generation before an attempted recomputation.
            calibrator = calibrator.clone()
            calibrator.reset_local_inst_error()
            calibrator._finger_flexion_offset = np.zeros((16, 3), dtype=float)
            self._mano_state.set_calibrator(calibrator)
            self._hand_config.param_inst_calib = calibrator.encode()
            # One known open/flat pose fully determines the fixed orientation
            # offset of every mounted IMU. The old pose_2 path compared a
            # naturally straight/together thumb against a synthetic, strongly
            # opposed thumb label and routinely invented 100+ degree dynamic
            # corrections. Pose-dependent closure belongs to the measured
            # fingertip-contact stage, not coarse mounting calibration.
            required_pose_indices = (0,)
            if not all(self._mano_state.calib_inst_pose_ready[i]
                       for i in required_pose_indices):
                self._set_calibration_status(
                    False, "缺少安装平展，请重采安装平展并计算 / Missing installation open; recapture installation open and compute")
                return
            try:
                candidate = calibrator.clone()
                raw_pose_0 = self._mano_state.calib_inst_pose_0.as_quat()[np.newaxis, :, :]
                label_pose_0 = np.asarray(mano_model_pose_0, dtype=float).reshape(1, 16, 3)
                local_inst_error = candidate.estimate_local_inst_error(
                    raw_pose_0, label_pose_0)
                candidate.set_local_inst_error(local_inst_error)
                candidate.clear_dynamic_inst_errors()
                candidate.quality_report["installation"] = {
                    "mode": "static_pose_0_only",
                    "dynamic_correction": {},
                    "pose_dependent_mode": "contact_fine_calibration_only",
                }

                self.validate_primary_calibration(candidate)
                self._mano_state.calib_inst_mano_pose_0 = \
                    candidate.get_mano_param(
                        self._mano_state.calib_inst_pose_0)
                self._mano_state.calib_inst_mano_pose_2 = trivial_mano_tensor.clone()
                self._mano_state.set_calibrator(candidate)
                self._invalidate_shape_and_wrist()
                self._hand_config.param_inst_calib = candidate.encode()
                self._set_calibration_status(
                    True, "Installation calibration passed using the static open-hand pose; "
                          "pose-dependent correction is handled by fingertip-contact calibration; "
                          "shape and wrist data were invalidated")
            except Exception as e:
                self._set_calibration_status(
                    False, f"Installation calibration was rejected: {e}; 重采安装平展 / recapture installation open; 如仍失败，重采根标定水平、垂直向上、垂直向下、侧翻（拇指朝上）、水平转动 / if persistent recapture root horizontal, vertical up, vertical down, roll (thumb up), horizontal rotation")
                logger.exception(f"installation calibration calculation error: {e}")
            return

        if trigger_type == MoCapCalibrateInstallationType.POSE_0:
            self._reset_installation_calibration_cache()
            calibrator = self._mano_state.get_calibrator()
            self._hand_config.param_inst_calib = calibrator.encode()
        try:
            if trigger_type == MoCapCalibrateInstallationType.POSE_0:
                open_sequence = get_seq_hand_pose_input(self._buffer, n=30, timeout=5)
                calibrate_pose = get_average_rotation(open_sequence)
                self._installation_open_xyzw = np.stack([frame.as_quat() for frame in open_sequence])
            else:
                calibrate_pose = get_averaged_hand_pose_input(self._buffer, 30, timeout=5)
        except Exception as exc:
            self._set_calibration_status(
                False, f"Installation calibration capture failed: {exc}")
            raise
        if trigger_type == MoCapCalibrateInstallationType.POSE_0:
            self._mano_state.calib_inst_pose_0 = calibrate_pose
            self._mano_state.calib_inst_mano_pose_0 = \
                calibrator.get_mano_param(calibrate_pose)
            self._mano_state.calib_inst_pose_ready[0] = True
            self._mano_state.calib_inst_pose_2 = trivial_mano_pose
            self._mano_state.calib_inst_pose_3 = trivial_mano_pose
            self._mano_state.calib_inst_mano_pose_2 = trivial_mano_tensor
            self._mano_state.calib_inst_mano_pose_3 = trivial_mano_tensor
            self._mano_state.calib_inst_pose_ready[1] = False
            self._mano_state.calib_inst_pose_ready[2] = False
            self._mano_state.calib_inst_pose_ready[3] = False
            candidate = calibrator.clone()
            candidate.reset_local_inst_error()
            self._mano_state.set_calibrator(candidate)
            self._hand_config.param_inst_calib = candidate.encode()
            self._invalidate_shape_and_wrist()
        elif trigger_type == MoCapCalibrateInstallationType.POSE_2:
            self._mano_state.calib_inst_pose_2 = calibrate_pose
            self._mano_state.calib_inst_mano_pose_2 = \
                self.mano_state.get_calibrator().get_mano_param(calibrate_pose)
            self._mano_state.calib_inst_pose_ready[2] = True
        elif trigger_type == MoCapCalibrateInstallationType.POSE_3:
            self._mano_state.calib_inst_pose_3 = calibrate_pose
            self._mano_state.calib_inst_mano_pose_3 = \
                self.mano_state.get_calibrator().get_mano_param(calibrate_pose)
            self._mano_state.calib_inst_pose_ready[3] = True
        else:
            logger.error(f"unknown installation calibration type: {trigger_type}")
            return
        self._set_calibration_status(
            True, f"Installation pose {trigger_type.value} was captured and passed the motion check")

    def update_parallel_adduct(self, trigger):
        """Capture a straight, adducted hold and store four-finger spread offsets."""
        if trigger != "capture":
            self._set_calibration_status(
                False, "parallel adduct capture expects the capture trigger",
                retry_steps=("parallel_adduct",))
            return
        calibrator = self._mano_state.get_calibrator()
        if calibrator is None or not calibrator.local_inst_calibrated:
            self._set_calibration_status(
                False, "Complete root and installation calibration first",
                retry_steps=("parallel_adduct",))
            return
        try:
            sequence = get_seq_hand_pose_input(self._buffer, n=90, timeout=8)
            imu = np.stack([frame.as_quat() for frame in sequence]).astype(np.float64)
            import json
            import tempfile
            from algorithm.parallel_adduct import fit_offsets
            from pathlib import Path
            document = {
                "side": self.hand_id.value,
                "channel_to_hand": list(self._hand_config.channel_to_hand or []),
                "fps": self._hand_config.fps,
                "hardware_id": self._hand_config.hardware_id,
                "usb_vid": self._hand_config.usb_vid,
                "usb_pid": self._hand_config.usb_pid,
                "param_inst_calib": self._hand_config.param_inst_calib,
                "param_shape_calib": self._hand_config.param_shape_calib,
            }
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "calibration.json"
                path.write_text(json.dumps(document), encoding="utf-8")
                from algorithm.solver import HandSolverEngine
                engine = HandSolverEngine(self.hand_id.value, path)
                fitted = fit_offsets(engine, imu, np.ones(len(imu), dtype=bool))
            degrees = [round(float(value), 3) for value in fitted["offsets_deg"]]
        except Exception as exc:
            self._set_calibration_status(
                False, f"Parallel adduct fit failed: {exc}",
                retry_steps=("parallel_adduct",))
            return
        self._pending_adduct = {
            "schema": "stouch-parallel-adduct-v1",
            "fingers": ["index", "middle", "ring", "little"],
            "offsets_deg": degrees,
            "window_s": [0.0, 0.0],
            "recording": "calibration-capture",
        }
        text = ", ".join(f"{value:+.1f}°" for value in degrees)
        self._set_calibration_status(
            True, f"Parallel adduct offsets (index, middle, ring, little): {text}. "
                  "Written when calibration is saved.")

    def commit_parallel_adduct(self):
        """Adduction offsets are stored in the hand calibration JSON by build_payload."""
        return None

    def update_fist_calibrator(self, trigger_type: MoCapCalibrateFistType):
        """四指握拳标定（思路一）：实测四指弯曲时的横向偏移并存入校准器。

        CAPTURE 采集一个握拳位姿；CALC 用 ``compute_finger_flexion_offset``
        解出四指 (twist, spread) 偏移，回写 ``param_inst_calib`` 持久化。
        """
        logger.debug(f"{trigger_type} fist calibration triggered")

        if trigger_type in (MoCapCalibrateFistType.RESET,
                            MoCapCalibrateFistType.CAPTURE,
                            MoCapCalibrateFistType.CALC):
            self._invalidate_return_open_validation(clear_fist_samples=True)

        if trigger_type in (MoCapCalibrateFistType.RESET, MoCapCalibrateFistType.CAPTURE):
            self._fist_pose = None
            self._fist_capture_xyzw = None
            self._fist_capture_dependency = None

        if trigger_type == MoCapCalibrateFistType.RESET:
            calibrator = self._mano_state.get_calibrator()
            if calibrator is not None and np.any(calibrator._finger_flexion_offset):
                calibrator._finger_flexion_offset = np.zeros((16, 3), dtype=float)
                self._hand_config.param_inst_calib = calibrator.encode()
            self._set_calibration_status(True, "Fist (four-finger) calibration was cleared")
            return

        calibrator = self._mano_state.get_calibrator()
        if calibrator is None or not calibrator.local_inst_calibrated:
            self._set_calibration_status(
                False, "Complete root and installation calibration first")
            return

        if trigger_type == MoCapCalibrateFistType.CAPTURE:
            calibrator = calibrator.clone()
            calibrator._finger_flexion_offset = np.zeros((16, 3), dtype=float)
            self._mano_state.set_calibrator(calibrator)
            self._hand_config.param_inst_calib = calibrator.encode()
            try:
                # 握拳采集用更长的帧数与超时，让用户把拳握稳再松开，避免"一闪而过"。
                calibrate_pose_seq = get_seq_hand_pose_input(self._buffer, n=150, timeout=10)
                calibrate_pose = get_average_rotation(calibrate_pose_seq)
                captured_xyzw = np.stack([frame.as_quat() for frame in calibrate_pose_seq])
            except Exception as exc:
                self._set_calibration_status(False, f"Fist capture failed: {exc}",
                                             retry_steps=("fist_capture",))
                raise
            self._fist_pose = calibrate_pose
            self._fist_capture_xyzw = captured_xyzw
            self._fist_capture_dependency = calibrator.dependency_token
            self._set_calibration_status(
                True, "Fist pose was captured and passed the motion check")
            return

        if trigger_type == MoCapCalibrateFistType.CALC:
            if self._fist_pose is None:
                self._set_calibration_status(False, "Capture the fist pose first", retry_steps=("fist_capture",))
                return
            if not self._fist_capture_is_current():
                self._set_calibration_status(False, "Fist capture belongs to another installation; recapture fist",
                                             retry_steps=("fist_capture",))
                return
            try:
                offset = calibrator.compute_finger_flexion_offset(
                    self._fist_pose.as_quat())
                # 回写并持久化，运行时 get_mano_param 会自动减去该偏移。
                self._hand_config.param_inst_calib = calibrator.encode()
                with self._mano_state.calibration_lock:
                    payload = self._hand_config.param_shape_calib
                    if (getattr(self, "_fist_capture_xyzw", None) is not None
                            and isinstance(payload, dict)
                            and isinstance(payload.get("motion_refit_samples"), dict)):
                        candidate = copy.deepcopy(payload)
                        candidate["motion_refit_samples"]["fist_xyzw"] = \
                            self._fist_capture_xyzw.tolist()
                        self._hand_config.param_shape_calib = candidate
            except Exception as exc:
                self._set_calibration_status(False, f"Fist offset solve failed: {exc}",
                                             retry_steps=("fist_capture",))
                logger.exception(f"fist offset solve error: {exc}")
                return
            # 用度表示的偏移摘要，便于用户在界面上核对是否合理。按手指聚合：
            # 每根手指取 MCP/PIP/DIP 三关节 twist(spread) 的平均值。
            tw_spread_deg = np.degrees(offset)[:, :2]
            finger_names = (("index", 1), ("middle", 4), ("little", 7), ("ring", 10))
            parts = []
            for name, mcp in finger_names:
                ids = (mcp, mcp + 1, mcp + 2)
                tw = float(np.mean(tw_spread_deg[list(ids), 0]))
                sp = float(np.mean(tw_spread_deg[list(ids), 1]))
                parts.append(f"{name} twist {tw:+.1f}° spread {sp:+.1f}°")
            summary = "; ".join(parts)
            if (self.calibration_workflow == "simplified"
                    and not getattr(self, "_include_return_open", False)):
                # Selecting this workflow explicitly omits the final check. A
                # failed or missing check is never converted into acceptance.
                self.skip_return_open_validation(workflow_omission=True)
                return
            self._set_calibration_status(
                True, f"Fist offset solved: {summary}")
            return

        logger.error(f"unknown fist calibration type: {trigger_type}")

    def skip_return_open_validation(self, *, workflow_omission=False):
        """Record an explicit skip without claiming that an open pose passed."""
        self._invalidate_return_open_validation()
        try:
            calibrator = self._mano_state.get_calibrator()
            if calibrator is None or not calibrator.local_inst_calibrated:
                raise ValueError("Complete root and installation calibration before skipping verification")
            with self._mano_state.calibration_lock:
                candidate = copy.deepcopy(self._hand_config.param_shape_calib)
                profile = candidate.get("sensor_motion_refit") if isinstance(candidate, dict) else None
                if (not isinstance(profile, dict)
                        or profile.get("calibration_policy") != "installation-neutral-verified-v1"):
                    raise ValueError("Complete fine source-motion calibration before skipping verification")
                if (candidate.get("depends_on") != calibrator.dependency_token
                        or profile.get("source_dependency") != calibrator.dependency_token):
                    raise ValueError("Wearing calibration belongs to another installation")
                samples = candidate.get("motion_refit_samples")
                fist = np.asarray(samples.get("fist_xyzw") if isinstance(samples, dict) else None,
                                  dtype=float)
                if (getattr(self, "_fist_pose", None) is None
                        or fist.ndim != 3 or fist.shape[1:] != (16, 4)
                        or len(fist) < 3 or not np.isfinite(fist).all()
                        or np.any(np.linalg.norm(fist, axis=-1) < 1e-8)):
                    raise ValueError("Complete fist capture and calculation before skipping verification")
                from common.calibration_validation import RETURN_OPEN_SKIP_POLICY, RETURN_OPEN_OMIT_POLICY
                profile.setdefault("quality", {})["return_open_validation"] = {
                    "passed": False, "status": "skipped",
                    "policy": RETURN_OPEN_OMIT_POLICY if workflow_omission else RETURN_OPEN_SKIP_POLICY,
                    "used_for_fit": False,
                    "count": 0,
                }
                self._hand_config.param_shape_calib = candidate
            from common.i18n import L
            self._set_calibration_status(
                True, L("已跳过平展验证；标定可保存，但平展尚未验收。",
                        "Open verification skipped; calibration can be saved, but the open pose is unverified."))
        except Exception as exc:
            cal = self._mano_state.get_calibrator()
            retry = (self._primary_retry_steps() if cal is None or not cal.local_inst_calibrated else
                     ("fist_capture",) if not self._fist_capture_is_current() else ("contact_compute",))
            self._set_calibration_status(False, str(exc),
                                         retry_steps=getattr(exc, "retry_steps", ()) or retry)

    def update_shape_calibrator(self, trigger_type: MoCapCalibrateShapeType):
        logger.debug(f"{trigger_type} shape calibration triggered")
        if trigger_type == MoCapCalibrateShapeType.VERIFY_OPEN:
            self._invalidate_return_open_validation()
            calibrator = self._mano_state.get_calibrator()
            if not calibrator or not calibrator.local_inst_calibrated:
                self._set_calibration_status(
                    False, "Complete root and installation calibration before return-open validation")
                return
            with self._mano_state.calibration_lock:
                payload = copy.deepcopy(self._hand_config.param_shape_calib)
            if (not isinstance(payload, dict)
                    or not isinstance(payload.get("sensor_motion_refit"), dict)):
                self._set_calibration_status(
                    False, "Complete fine source-motion calibration before return-open validation")
                return
            try:
                capture = get_seq_hand_pose_input(self._buffer, n=90, timeout=8)
                return_open_xyzw = np.stack([frame.as_quat() for frame in capture])
            except Exception as exc:
                self._set_calibration_status(False, f"Return-open capture failed: {exc}")
                raise
            try:
                from algorithm.motion_refit_calibration import verify_return_open
                candidate_payload = verify_return_open(
                    installation=calibrator.encode(),
                    contact_payload=payload,
                    side=self._mano_state.hand_id.value,
                    hardware_id=self._hand_config.calibration_hardware_id,
                    return_open_xyzw=return_open_xyzw,
                )
                validation = candidate_payload.get("sensor_motion_refit", {}).get(
                    "quality", {}).get("return_open_validation", {})
                if not isinstance(validation, dict) or validation.get("passed") is not True:
                    raise ValueError("Return-open validation did not pass")
                with self._mano_state.calibration_lock:
                    self._hand_config.param_shape_calib = candidate_payload
                from common.i18n import L
                self._set_calibration_status(
                    True, (L("平展验证通过，输出手型合格；输入姿势有轻微差异，已记录，可保存标定。",
                             "Return-open validation passed; output is within tolerance. "
                             "Small input-pose differences were recorded; this calibration is ready to save")
                           if validation.get('input_reference_warning_joint_ids') else
                           L("平展验证通过，可以保存标定。",
                             "Return-open validation passed; this calibration is ready to save")))
            except Exception as exc:
                self._set_calibration_status(False, getattr(exc, 'user_message', f"Return-open validation was rejected: {exc}"),
                                             retry_steps=getattr(exc, 'retry_steps', ()) or ('verify_open',))
            return

        all_gathered_pose = [
            self._mano_state.calib_shape_index,
            self._mano_state.calib_shape_middle,
            self._mano_state.calib_shape_ring,
            self._mano_state.calib_shape_little
        ]
        if trigger_type == MoCapCalibrateShapeType.RESET:
            self._reset_shape_calibration_cache()
            self._hand_config.param_shape_calib = None
            self._reset_wrist_calibration_cache()
            self._set_calibration_status(
                True, "Fine calibration was cleared; wrist calibration was invalidated")
            return

        contact_captures = {
            MoCapCalibrateShapeType.INDEX: self._mano_state.calib_shape_index,
            MoCapCalibrateShapeType.MIDDLE: self._mano_state.calib_shape_middle,
            MoCapCalibrateShapeType.RING: self._mano_state.calib_shape_ring,
            MoCapCalibrateShapeType.LITTLE: self._mano_state.calib_shape_little,
        }
        if trigger_type not in contact_captures and trigger_type != MoCapCalibrateShapeType.CALC:
            logger.error(f"unknown shape calibration type: {trigger_type}")
            return
        self._invalidate_fine_calibration_result()
        if trigger_type in contact_captures:
            # Clear before sampling: a failed recapture cannot reuse the old
            # contact, while the other three captures stay available.
            contact_captures[trigger_type].clear()
        calibrator = self.mano_state.get_calibrator()
        try:
            self.validate_primary_calibration()
        except Exception as exc:
            self._invalidate_fine_calibration_result()
            try:
                if calibrator is not None:
                    invalid = calibrator.clone()
                    invalid.reset_local_inst_error()
                    self._mano_state.set_calibrator(invalid)
                    self._hand_config.param_inst_calib = invalid.encode()
                else:
                    self._hand_config.param_inst_calib = None
            except Exception:
                self._mano_state.set_calibrator(None)
                self._hand_config.param_inst_calib = None
            self._set_calibration_status(False, str(exc),
                                         retry_steps=getattr(exc, 'retry_steps', ()) or self._primary_retry_steps())
            return

        if trigger_type == MoCapCalibrateShapeType.CALC:
            if any([not x for x in all_gathered_pose]):
                missing_contacts = tuple(f"contact_{name}" for name, frames in
                                         zip(("index", "middle", "ring", "little"), all_gathered_pose)
                                         if not frames)
                self._set_calibration_status(
                    False, "Capture the missing fingertip contacts first", retry_steps=missing_contacts)
                return
            try:
                if not self._mano_state.calib_inst_pose_ready[0]:
                    raise CalibrationQualityError(
                        "Capture the current open-hand installation pose before fine calibration")
                contact_names = ("index", "middle", "ring", "little")
                contact_anchors = {}
                capture_quality = {}
                for name, raw_capture in zip(contact_names, all_gathered_pose):
                    try:
                        mapped_frames = [calibrator.get_mano_param(frame) for frame in raw_capture]
                        anchor, stability = _robust_average_mano_pose(mapped_frames)
                    except Exception as exc:
                        labels = {"index": "食指 / index", "middle": "中指 / middle",
                                  "ring": "无名指 / ring", "little": "小指 / little"}
                        raise CalibrationQualityError(
                            f"{labels[name]} 对指 / contact: {exc}; 请只重采该对指后重新计算 / "
                            "recapture this contact and recompute", retry_steps=(f"contact_{name}",)) from exc
                    contact_anchors[name] = anchor
                    capture_quality[name] = stability

                from algorithm.contact_compute import compute_contact_job, _compute_contact_job
                from common.i18n import get_lang
                request = {
                    "contact_anchors": {name: anchor.detach().cpu().tolist()
                                        for name, anchor in contact_anchors.items()},
                    "capture_quality": copy.deepcopy(capture_quality),
                    "lang": get_lang(),
                    "side": self._mano_state.hand_id.value,
                    "compute_device": str(self._mano_state.compute_device),
                    "installation": copy.deepcopy(calibrator.encode()),
                    "hardware_id": self._hand_config.calibration_hardware_id,
                    "neutral_xyzw": (self._installation_open_xyzw.copy()
                                     if getattr(self, '_installation_open_xyzw', None) is not None
                                     else self._mano_state.calib_inst_pose_0.as_quat()[None, :, :].copy()),
                    "contacts_xyzw": {
                        name: np.stack([frame.as_quat() for frame in frames])
                        for name, frames in zip(contact_names, all_gathered_pose)
                    },
                    "depends_on": calibrator.dependency_token,
                    "shape_calibration_id": str(uuid4()),
                }
                executor = getattr(self, '_contact_compute_executor', None)
                if executor is None:
                    result, contact_calibrator = _compute_contact_job(request, include_calibrator=True)
                else:
                    result = executor.submit(compute_contact_job, request).result()
                if not result["ok"]:
                    raise _ContactComputeError(result["message"], result["retry_steps"])
                candidate_payload = result["payload"]
                shape_params = torch.tensor(candidate_payload["params"], dtype=torch.float32)
                if executor is not None:
                    contact_calibrator = ContactConstraintCalibrator.decode(
                        candidate_payload["contact_calibrator"], shape_params=shape_params)
                with self._mano_state.calibration_lock:
                    self._mano_state.set_shape_params(shape_params)
                    self._mano_state.set_contact_calibrator(contact_calibrator)
                    self._mano_state.shape_calibration_id = candidate_payload["shape_calibration_id"]
                    self._hand_config.param_shape_calib = candidate_payload
                source_quality = candidate_payload.get('sensor_motion_refit', {}).get('quality', {})
                source_gap = source_quality.get('worst_captured_p95_gap_mm')
                quality_message = (f"Captured source-pose p95 gap is {source_gap:.1f}mm. "
                                   if isinstance(source_gap, (int, float)) else "")
                self._set_calibration_status(
                    True, f"Fine contact and source-motion calibration passed; "
                          + quality_message +
                          "The source-motion profile will be saved with this calibration")
                if self._fist_capture_is_current():
                    # Refitting contacts changes the profile, not the measured
                    # fist. Reattach/recompute that current capture, without IO.
                    self.update_fist_calibrator(MoCapCalibrateFistType.CALC)
            except Exception as exc:
                self._invalidate_fine_calibration_result()
                self._set_calibration_status(
                    False, getattr(exc, 'user_message', f"Fine contact calibration was rejected: {exc}; 无法唯一确定来源，请重采食指、中指、无名指、小指对指并重新计算 / source is uncertain; recapture index, middle, ring and little contacts and compute again"),
                    retry_steps=getattr(exc, 'retry_steps', ()) or
                    ('contact_index', 'contact_middle', 'contact_ring', 'contact_little'))
                logger.exception(f"contact calibration calculation error: {exc}")
            return

        try:
            calibrate_pose_seq = get_seq_hand_pose_input(self._buffer, n=90, timeout=4)
        except Exception as exc:
            from common.calibration_workflow import step_id
            self._set_calibration_status(
                False, f"Fine calibration capture failed: {exc}",
                retry_steps=(step_id('shape', trigger_type),))
            raise
        contact_captures[trigger_type][:] = calibrate_pose_seq
        self._set_calibration_status(
            True, f"Contact pose {trigger_type.value} was captured; "
                  "keep the thumb tip touching the target fingertip")

    def update_shape_keypoint_calibrator(self, trigger_type: MoCapCalibrateShapeKeyPointType):
        logger.info(f"{trigger_type} keypoint shape calibration triggered")
        calibrator = self.mano_state.get_calibrator()
        if not calibrator or not calibrator.local_inst_calibrated:
            self._set_calibration_status(False, "请先完成根标定和安装标定")
            return
        if trigger_type == MoCapCalibrateShapeKeyPointType.RESET:
            self._reset_shape_calibration_cache()
            self._hand_config.param_shape_calib = None
            self._reset_wrist_calibration_cache()
            self._set_calibration_status(True, "关键点手型标定已清空")
            return
        elif trigger_type == MoCapCalibrateShapeKeyPointType.CALC:
            try:
                if not all(self._mano_state.calib_shape_keypoint_ready[1:22]):
                    missing = [str(i) for i, ready in enumerate(
                        self._mano_state.calib_shape_keypoint_ready[1:22], start=1) if not ready]
                    raise CalibrationQualityError(f"关键点未采齐: {', '.join(missing)}")
                device = self._mano_state.compute_device
                # The MANO reference has three thumb landmarks and four on
                # every other finger; T_MCP (index 0) is intentionally omitted.
                input_points = torch.from_numpy(
                    self._mano_state.calib_shape_keypoints[1:22]).to(
                        device=device, dtype=torch.float32)
                with torch.no_grad():
                    output = self._mano_state.mano_layer(
                        torch.zeros(1, 48, device=device),
                        torch.zeros(1, 10, device=device),
                    ).verts.squeeze(0)[keypoints_verts_ids.to(device)]
                input_points_aligned = point_match(input_points, output)
                shape_params = get_optimized_shape_params_from_keypoints(
                    input_points_aligned, keypoints_verts_ids,
                    self._mano_state.hand_id.value, iter_num=500,
                    compute_device=device)
                if not bool(torch.isfinite(shape_params).all()) or float(torch.max(torch.abs(shape_params))) >= 2.99:
                    raise CalibrationQualityError("关键点手型参数无效或触及安全边界")
                with torch.no_grad():
                    fitted = self._mano_state.mano_layer(
                        torch.zeros(1, 48, device=device),
                        shape_params.to(device).reshape(1, 10),
                    ).verts.squeeze(0)[keypoints_verts_ids.to(device)]
                input_eval = torch.cat([
                    input_points_aligned[:-2], input_points_aligned[-2:].mean(0, keepdim=True)], dim=0)
                fitted_eval = torch.cat([
                    fitted[:-2], fitted[-2:].mean(0, keepdim=True)], dim=0)
                rms_mm = float(torch.sqrt(torch.mean((fitted_eval - input_eval) ** 2)).item() * 1000.0)
                if rms_mm > 10.0:
                    raise CalibrationQualityError(f"关键点拟合 RMS {rms_mm:.1f}mm 超过 10mm")
                self._mano_state.set_shape_params(shape_params)
                self._mano_state.set_contact_calibrator(None)
                self._mano_state.shape_calibration_id = str(uuid4())
                self._hand_config.param_shape_calib = {
                    "mode": "shape_keypoints_v1",
                    "params": shape_params.numpy().tolist(),
                    "depends_on": calibrator.dependency_token,
                    "shape_calibration_id": self._mano_state.shape_calibration_id,
                    "quality_report": {"keypoint_rms_mm": rms_mm},
                }
                self._reset_wrist_calibration_cache()
                self._set_calibration_status(True, f"关键点手型标定通过，RMS {rms_mm:.1f}mm")
            except Exception as exc:
                self._set_calibration_status(False, f"关键点手型标定未采用: {exc}")
                logger.exception(f"keypoint shape calibration error: {exc}")
        else:
            if MoCap is None or MoCap().wrist_tracker is None:
                self._set_calibration_status(False, "未启用腕部 Tracker，无法采集手型关键点")
                return
            pos = get_averaged_tracker_position_input(
                MoCap().wrist_tracker.buffer, MoCapHandIDEnum.SPIKE)
            keypoint_name, keypoint_index = trigger_type.value
            self._mano_state.calib_shape_keypoints[keypoint_index] = pos
            self._mano_state.calib_shape_keypoint_ready[keypoint_index] = True
            self._set_calibration_status(True, f"关键点 {keypoint_name} 已采集")

    def update_wrist_calibrator(self, trigger_type: MoCapCalibrateWristType):
        logger.debug(f"{trigger_type} wrist calibration triggered")
        if trigger_type == MoCapCalibrateWristType.RESET:
            self._reset_wrist_calibration_cache()
            self._set_calibration_status(True, "腕部标定已清空")
            return
        elif trigger_type == MoCapCalibrateWristType.CALC:
            try:
                if MoCap is None or MoCap().wrist_tracker is None:
                    raise CalibrationQualityError("未启用腕部 Tracker")
                if not all(self._mano_state.calib_wrist_pose_ready):
                    missing = [str(i) for i, ready in enumerate(
                        self._mano_state.calib_wrist_pose_ready) if not ready]
                    raise CalibrationQualityError(f"腕部指尖点未采齐: {', '.join(missing)}")
                hand_tracker_pos = get_averaged_tracker_position_input(
                    MoCap().wrist_tracker.buffer, self._mano_state.hand_id)
                hand_tracker_rot = get_averaged_tracker_rotation_input(
                    MoCap().wrist_tracker.buffer, self._mano_state.hand_id)
                distal_pos_mano = self._mano_state.get_distal_pos()
                distal_pos_tracker = np.stack([
                    self._mano_state.calib_wrist_thumb_tip_pos,
                    self._mano_state.calib_wrist_index_tip_pos,
                    self._mano_state.calib_wrist_middle_tip_pos,
                    self._mano_state.calib_wrist_ring_tip_pos,
                    self._mano_state.calib_wrist_little_tip_pos
                ])
                candidate = WristPoseCalibrator(
                    hand_tracker_rot, hand_tracker_pos,
                    distal_pos_mano, distal_pos_tracker)
                self._mano_state.wrist_calibrator = candidate
                pose_calibrator = self._mano_state.get_calibrator()
                shape_dependency = self._mano_state.shape_calibration_id or "neutral-shape"
                self._hand_config.param_wrist_calib = {
                    "calibrator": candidate.encode(),
                    "depends_on_pose": pose_calibrator.dependency_token if pose_calibrator else None,
                    "depends_on_shape": shape_dependency,
                }
                self._set_calibration_status(
                    True, f"腕部标定通过，RMS {candidate.quality_report['rms_error_mm']:.1f}mm")
            except Exception as exc:
                self._set_calibration_status(False, f"腕部标定未采用: {exc}")
                logger.exception(f"wrist calibration error: {exc}")
            return

        if MoCap().wrist_tracker is None:
            self._set_calibration_status(False, "未启用腕部 Tracker")
            return
        try:
            pos = get_averaged_tracker_position_input(
                MoCap().wrist_tracker.buffer, MoCapHandIDEnum.SPIKE)
        except Exception as exc:
            self._set_calibration_status(False, f"腕部指尖采集失败: {exc}")
            raise
        if trigger_type == MoCapCalibrateWristType.THUMB:
            self._mano_state.calib_wrist_thumb_tip_pos = pos
            ready_idx = 0
        elif trigger_type == MoCapCalibrateWristType.INDEX:
            self._mano_state.calib_wrist_index_tip_pos = pos
            ready_idx = 1
        elif trigger_type == MoCapCalibrateWristType.MIDDLE:
            self._mano_state.calib_wrist_middle_tip_pos = pos
            ready_idx = 2
        elif trigger_type == MoCapCalibrateWristType.RING:
            self._mano_state.calib_wrist_ring_tip_pos = pos
            ready_idx = 3
        elif trigger_type == MoCapCalibrateWristType.LITTLE:
            self._mano_state.calib_wrist_little_tip_pos = pos
            ready_idx = 4
        else:
            self._set_calibration_status(False, f"未知腕部标定类型: {trigger_type}")
            return
        self._mano_state.calib_wrist_pose_ready[ready_idx] = True
        self._set_calibration_status(True, f"腕部指尖点 {trigger_type.value} 已采集")

    # ============================================================
    # 状态转换回调
    # ============================================================

    def on_enter_unconnected(self):
        if not self._hand_config.enabled:
            self._flags.shutdown = True
            return

        # 停止旧线程
        if self._thread is not None:
            if self._thread.is_alive():
                self._kill_switch.set()
                self._thread.join(timeout=1)
                if self._thread.is_alive():
                    logger.warning("IMU receiver did not stop before reconnect")
            else:
                self._thread = None

        self._ws_connected = False

        # 接收线程自身负责连接与重连；状态机只负责线程生命周期。
        self._ws_connected = True

    def on_enter_connected(self):
        if self._thread is None:
            self._kill_switch.clear()
            args = (
                self._kill_switch,
                self._hand_config.serial_port,
                self._hand_config.usb_vid,
                self._hand_config.usb_pid,
                self._hand_config.channel_to_hand,
                self._buffer,
                self._update_missing_imu_ids,
                self._usb_pressure_sensor.buffer,
                self._update_firmware_version,
                self._calibration_diagnostics_state,
            )
            t = threading.Thread(
                target=hand_usb_receiver,
                args=args,
            )
            t.daemon = True
            t.start()
            self._thread = t
            logger.info("[Hand] STM32 USB CDC 接收线程已启动")

    def on_enter_exited(self):
        self._kill_switch.set()
        if self._thread is not None:
            if self._thread.is_alive():
                self._thread.join(timeout=1)
        self._ws_connected = False
        self._buffer.reset()
        self._thread = None
        self._kill_switch.clear()
