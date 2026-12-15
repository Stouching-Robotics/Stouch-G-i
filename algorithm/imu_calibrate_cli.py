#!/usr/bin/env python3
"""imu_calibrate_cli.py — STM32 16-IMU 手套标定后端（无交互向导）

提供 ``ImuCalibrationCLI`` 后端，供 GUI 与 SDK 复用：连接 STM32 手套、驱动
``HandStateMachine`` 状态机、采集 16-IMU 标定位姿，并经 ``build_payload()``
输出独立 JSON 标定文件（**不修改 config.json**、默认不覆盖已有文件）。

求解完全复用 ``algorithm/hand/hand.py::HandStateMachine`` 的 update_*_calibrator：
采集（get_averaged_hand_pose_input / get_seq_hand_pose_input）内置静止度检查
（RMS≤3°、峰值≤8°），CALC 内置质量门（根残差≤15°、接触间隙≤2mm）。

原交互式终端向导（run_all / run_step / --check-stream 等）已移除；标定流程
改由 ``gui/imu_calibration_gui.py`` 与 ``algorithm/calibration_session.py`` 驱动。
"""

from __future__ import annotations

import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from common.paths import APP_ROOT

_PROJECT_ROOT = APP_ROOT
if not getattr(sys, "frozen", False) and str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
from loguru import logger

from common.enums import MoCapHandIDEnum
from glove_io.device_registry import (
    list_matching_ports,
    load_device_registry,
    resolve_glove,
)
from common.motion_stability import MOTION_WINDOW_FRAMES, rotation_rms_degrees
import common.usb_cdc as usb_cdc_mod

# torch, HandStateMachine, ManoState and MoCapConfig are imported inside
# boot() instead of here.  Together they pull in torch, the hand model and the
# pydantic datamodels (~2 s of imports) and are only needed once a glove is
# actually connected, so the GUI can show its window before paying for them.

# 接收线程断连/重连时刷 INFO，标定后端只需要告警级
logger.remove()
logger.add(sys.stderr, level="WARNING")


class ConfigError(Exception):
    """配置或环境问题。"""


class StreamError(Exception):
    """IMU 数据流不可用。"""


def compute_motion_rms(buffer, n: int = MOTION_WINDOW_FRAMES, imu_ids=None) -> tuple[float, float]:
    """最近 n 帧的运动 RMS（度）。返回 (整体 RMS, 最差单 IMU RMS)。

    imu_ids 限定检查范围；根标定只检查手腕 (0,)，后续阶段检查全手。
    只用 peek() 读，不推进任何 pull 游标——与 sample_imu_quat_from_msg_buffer
    的采集逻辑互不干扰。
    """
    counter = buffer.get_counter()
    frames = []
    for k in range(min(n, counter)):
        frame, _, err = buffer.peek(counter - 1 - k)
        if err is None and frame is not None and getattr(frame, "imu_rotation", None) is not None:
            frames.append(frame)
    if len(frames) < 5:
        return 0.0, 0.0
    rms_per_imu = rotation_rms_degrees(np.stack([f.imu_rotation.as_quat() for f in frames]))
    if imu_ids is not None:
        rms_per_imu = rms_per_imu[np.asarray(tuple(imu_ids), dtype=int)]
    return float(np.mean(rms_per_imu)), float(np.max(rms_per_imu))


def default_out_path(side: str = "right") -> Path:
    """默认输出路径（calibration/ 目录，与 imu_calibration.json 同目录）。
    同秒重复运行时自动加 -1/-2… 后缀，绝不覆盖旧文件。"""
    base = _PROJECT_ROOT / "calibration"
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = "imu_calibration_left" if side == "left" else "imu_calibration"
    candidate = base / f"{prefix}_{ts}.json"
    if not candidate.exists():
        return candidate
    for k in range(1, 1000):
        alt = base / f"{prefix}_{ts}-{k}.json"
        if not alt.exists():
            return alt
    raise RuntimeError(
        f"Could not allocate a unique calibration output name in {base}")


class ImuCalibrationCLI:
    def __init__(self, args):
        self.args = args
        self.hand = None
        self.hand_config = None
        self.config = None
        self.bound_serial = ""
        self._loop_stop = threading.Event()
        self._loop_thread = None

    @staticmethod
    def _serial_for_port(serial_port: str | None) -> str:
        """Reverse-lookup the USB serial for an explicit COM port, else ""."""
        wanted = str(serial_port or "").strip()
        if not wanted:
            return ""
        for port in list_matching_ports():
            if str(port.device) == wanted:
                return str(port.serial_number or "").upper()
        return ""

    # ---------------------------------------------------------------- boot
    def boot(self) -> None:
        if self._loop_thread is not None and self._loop_thread.is_alive():
            raise StreamError("The previous calibration session is still running")
        self._loop_stop.clear()
        # Heavy imports deferred here (see module doc note): they are only
        # needed when a glove is actually connected, not to show the GUI.
        import torch
        from common.datamodels import MoCapConfig
        from algorithm.hand import HandStateMachine
        from algorithm.hand_model import ManoState

        config, err = MoCapConfig.read_from_disk(str(self.args.config))
        if err is not None:
            raise ConfigError(f"读取配置失败: {err}")
        hand_side = MoCapHandIDEnum(self.args.side)
        hc = (config.left_hand_config if hand_side == MoCapHandIDEnum.LEFT
              else config.right_hand_config)
        if hc is None:
            raise ConfigError(f"config.json 没有 {hand_side.value}_hand_config")
        if hc.transport != "usb_cdc":
            raise ConfigError(
                f"{hand_side.value}手输入不是 STM32 USB CDC，请先切换为 USB 模式")
        if self.args.serial_port:
            hc.serial_port = self.args.serial_port
            self.bound_serial = self._serial_for_port(hc.serial_port)
        else:
            hc.serial_port, self.bound_serial = resolve_glove(
                hand_side.value, self.args.registry,
                allow_single_unbound=True)
        if self.args.fps:
            hc.fps = self.args.fps
        self.hand_config = hc
        self.config = config

        # 显式 ManoState（LEFT/RIGHT / CPU）。
        mano_state = ManoState(
            identifier=hand_side.value,
            hand_id=hand_side,
            device=torch.device("cpu"),
        )
        self.hand = HandStateMachine(
            hc, mano_state=mano_state)
        self.hand.set_calibration_workflow(
            getattr(self.args, "calibration_workflow", "simplified"),
            include_return_open=getattr(self.args, "include_return_open", False))

        def _drive():
            # 无 GUI 时驱动状态机 unconnected→connected→spin，
            # 与 pc/main_gui_v2.py background_loop 的 m.loop()+sleep 同模式。
            while not self._loop_stop.is_set():
                try:
                    self.hand.loop()
                except Exception as exc:
                    logger.warning(f"state loop: {exc}")
                # wait() returns immediately once shutdown() sets _loop_stop,
                # so closing the calibration window no longer waits out the
                # full 0.5 s inter-loop sleep.
                self._loop_stop.wait(0.5)

        self._loop_thread = threading.Thread(target=_drive, name="hand-loop", daemon=True)
        self._loop_thread.start()

        # 阶段1：接收线程已启动（on_enter_connected 创建 hand._thread）
        deadline = time.monotonic() + self.args.startup_timeout
        while time.monotonic() < deadline:
            thread = getattr(self.hand, "_thread", None)
            if thread is not None and thread.is_alive():
                break
            time.sleep(0.2)
        else:
            raise StreamError(self._port_help_text())

        # 阶段2：缓冲区内出现新帧
        baseline = self.hand.buffer.get_counter()
        deadline = time.monotonic() + self.args.startup_timeout
        while time.monotonic() < deadline:
            if self.hand.buffer.get_counter() > baseline:
                break
            time.sleep(0.2)
        else:
            raise StreamError(self._port_help_text())

        # 阶段3：16 路全部在线
        if not self.wait_stream_healthy(self.args.startup_timeout):
            raise StreamError(self._port_help_text())

        # 阶段4：BNO055 冷启动漂移稳定。掉电/重连后 gyro-bias 需要数秒收敛，
        # 且固件不上报 CALIB_STAT（host 无从得知）；采集标定前先等手套静止
        # 稳定，避免把冷启动漂移采进标定（与 live 的预热门控同一策略）。
        # GUI 连接阶段不需要这一步：GUI 的自动采集在每次采集前都用更严的
        # RMS 阈值做静止门控，冷启动漂移同样会被拦住。连接因此只做串口 +
        # 16 路 IMU 就绪检查，保持快速。
        if not getattr(self.args, "skip_settle", False):
            self.wait_stream_settle()

    def wait_stream_settle(self, rms_deg: float = 1.0, duration_s: float = 2.0,
                           timeout_s: float = 30.0) -> None:
        """Wait until the 16-IMU stream has been continuously statically settled."""
        deadline = time.monotonic() + float(timeout_s)
        settle_start = None
        while time.monotonic() < deadline:
            rms, _ = compute_motion_rms(self.hand.buffer, 30)
            if rms < rms_deg:
                if settle_start is None:
                    settle_start = time.monotonic()
                if time.monotonic() - settle_start >= duration_s:
                    return
            else:
                settle_start = None
            time.sleep(0.1)
        logger.warning(
            f"手套在 {timeout_s:.0f}s 内未完全静止（运动 RMS 未稳定到 "
            f"{rms_deg}°）；直接继续。若标定结果异常，请把手套放平静止数秒再重试。")

    def _port_help_text(self) -> str:
        ports = usb_cdc_mod.list_serial_ports()
        if not ports:
            head = "未检测到任何串口设备。"
        else:
            head = "未找到 / 未收到 STM32 IMU 数据。当前串口:"
            for dev, desc, vid, pid in ports:
                vid_s = f"{vid:#06x}" if vid is not None else "?"
                pid_s = f"{pid:#06x}" if pid is not None else "?"
                head += f"\n  {dev}  {desc}  (VID={vid_s} PID={pid_s})"
        head += "\n请确认手套已插入 USB、串口未被其他上位机占用，然后重试。"
        return head

    def wait_stream_healthy(self, timeout: float, min_frames: int = 5) -> bool:
        baseline = self.hand.buffer.get_counter()
        start = time.monotonic()
        while time.monotonic() - start < timeout:
            if (not self.hand.missing_imu_ids
                    and self.hand.buffer.get_counter() > baseline + min_frames):
                return True
            time.sleep(0.25)
        return False

    # --------------------------------------------------------------- output
    def build_payload(self) -> dict:
        hc = self.hand_config
        shape_payload = hc.param_shape_calib
        profile = (shape_payload.get("sensor_motion_refit")
                   if isinstance(shape_payload, dict) else None)
        if (isinstance(profile, dict)
                and profile.get("calibration_policy") == "installation-neutral-verified-v1"):
            from common.calibration_validation import is_return_open_skipped
            quality = profile.get("quality")
            validation = quality.get("return_open_validation") if isinstance(quality, dict) else None
            passed = isinstance(validation, dict) and validation.get("passed") is True
            skipped = is_return_open_skipped(validation)
            samples = shape_payload.get("motion_refit_samples")
            if skipped and isinstance(samples, dict) and "return_open_xyzw" in samples:
                raise ValueError("Skipped return-open validation must not contain verification captures")
            if not passed and not skipped:
                raise ValueError(
                    "Return-open validation is required before saving this calibration; "
                    "complete the return-open verification step or explicitly skip it")
        cal = self.hand.mano_state.raw2mano_calibrator
        cc = self.hand.mano_state.contact_calibrator
        qr_shape = cc.quality_report if cc is not None else {}
        root_q = cal.quality_report.get("root", {}) if cal is not None else {}
        return {
            "schema_version": 1,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "tool": "imu_calibrate_cli",
            "side": self.args.side,
            "hardware_id": hc.hardware_id,
            "calibration_hardware_id": hc.calibration_hardware_id,
            "channel_to_hand": list(hc.channel_to_hand),
            "usb_vid": hc.usb_vid,
            "usb_pid": hc.usb_pid,
            "usb_serial": self.bound_serial
            or load_device_registry(self.args.registry)[self.args.side]["usb_serial"],
            "fps": hc.fps,
            # param_inst_calib / param_shape_calib 与 config.json 的 schema 完全一致，
            # 可直接回灌 MoCapHandConfig 重建（见验证步骤 4）。
            "param_inst_calib": hc.param_inst_calib,
            "param_shape_calib": hc.param_shape_calib,
            **({"parallel_adduct": None}
               if not getattr(self.hand, "include_parallel_adduct", True)
               else {"parallel_adduct": self.hand._pending_adduct}
               if getattr(self.hand, "_pending_adduct", None) else {}),
            "quality": {
                "root": {
                    "max_residual_deg": root_q.get("max_residual_deg"),
                    "used_poses": root_q.get("used_poses"),
                    **({"method": root_q["method"],
                        "independent_axes_validated": root_q.get("independent_axes_validated")}
                       if "method" in root_q else {}),
                },
                "installation": {
                    "mode": (cal.quality_report.get("installation", {}).get("mode")
                             if cal is not None else None),
                    "local_inst_calibrated": bool(getattr(cal, "local_inst_calibrated", False)),
                },
                "shape": {k: v.get("after_gap_mm") for k, v in qr_shape.items()},
            },
        }

    # ------------------------------------------------------------- teardown
    def shutdown(self) -> None:
        self._loop_stop.set()
        if self.hand is not None:
            try:
                self.hand.shutdown()  # 置 _flags.shutdown，loop() 转入 exited
            except Exception:
                pass
            try:
                self.hand._kill_switch.set()
            except Exception:
                pass
            thread = getattr(self.hand, "_thread", None)
            if thread is not None and thread.is_alive():
                thread.join(timeout=2)
        if self._loop_thread is not None and self._loop_thread.is_alive():
            self._loop_thread.join(timeout=2)
