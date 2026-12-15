#!/usr/bin/env python3
"""Qt (PySide6) GUI for HAND2mm left/right 16-IMU calibration, zh/en switchable.

Replaces the former Dear PyGui window.  PySide6 classes are imported at module
level (they are inert until a QApplication exists), but no QApplication is
created at import time, so headless imports stay safe.  The public entry point
remains ``main(argv) -> int``, so no launcher change is needed.

The Qt window reuses the existing HAND calibration engine through
``CalibrationController`` (a plain ``threading.Thread`` per background job, no
QThread), and keeps producing the same calibration JSON payload via
``ImuCalibrationCLI.build_payload()``, so ``select_calibration_files`` in the
live viewer still reads it unchanged.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import multiprocessing
from dataclasses import dataclass, replace
from datetime import datetime
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import sys
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation as R

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFrame, QHBoxLayout,
    QLabel, QLineEdit, QMessageBox, QProgressBar, QPushButton, QScrollArea,
    QSplitter, QVBoxLayout, QWidget,
)


def _sdk_root(start):
    for parent in [start, *start.parents]:
        if (parent / "algorithm").is_dir():
            return parent
    raise RuntimeError("cannot locate SDK root")


if getattr(sys, "frozen", False):
    BUNDLE_ROOT = Path(sys._MEIPASS)
    # Device bindings and generated calibration JSON must survive one-file
    # extraction cleanup, so all mutable files live beside the exe.
    PROJECT_ROOT = Path(sys.executable).resolve().parent
else:
    BUNDLE_ROOT = PROJECT_ROOT = _sdk_root(Path(__file__).resolve().parent)
if str(BUNDLE_ROOT) not in sys.path:
    sys.path.insert(0, str(BUNDLE_ROOT))

from gui.calibration_diagnostics import CalibrationExceptionHooks  # noqa: E402
from common.motion_stability import DEFAULT_STABLE_RMS_DEG, MOTION_WINDOW_FRAMES, STABLE_HOLD_S

from common.enums import (  # noqa: E402
    MoCapCalibrateInstallationType,
    MoCapCalibrateRootType,
    MoCapCalibrateShapeType,
    MoCapCalibrateFistType,
)
from common.calibration_limits import (  # noqa: E402
    ROOT_AXIS_RESIDUAL_LIMIT_DEG, ROOT_POSE_ANGLE_TOLERANCE_DEG,
    ROOT_LEVEL_ANGLE_TOLERANCE_DEG, ROOT_POSE_ANGLE_WARN_OFF_DEG,
)
from sdk.device import (  # noqa: E402
    GloveDeviceError,
    clear_glove_bindings as _clear_registry_bindings,
    link_kind_of,
    list_matching_ports,
    load_device_registry,
    set_glove_serial,
)
from common.usb_cdc import (  # noqa: E402
    firmware_hand_side,
)
from common.i18n import (  # noqa: E402
    L, get_lang, is_en, set_lang,
)
from sdk.calibration import (  # noqa: E402
    ImuCalibrationCLI,
    compute_motion_rms,
    default_out_path,
    get_average_rotation,
)
from gui import APP_VERSION, versioned_window_title  # noqa: E402
from gui.calibration_pose_preview import (  # noqa: E402
    CalibrationPosePreview,
    PREVIEW_HEIGHT,
    PREVIEW_WIDTH,
)
from gui.calibration_orientation_guide import (  # noqa: E402
    CalibrationOrientationGuide, build_orientation_state,
)
from sdk import get_version  # noqa: E402


@dataclass(frozen=True)
class CalibrationStep:
    title: str
    instruction: str
    hold: str
    action: str
    flow: str
    trigger: object
    preview_index: int | None = None
    preview_path: str | None = None


def _yaw_step(side: str) -> CalibrationStep:
    """Root yaw step: the turn direction depends on the hand side.

    LEFT 手"水平右转"即指尖朝身体中线；RIGHT 手需"水平左转"才同样指尖朝内，
    两手指尖朝内、掌心相对。ROLL 翻掌方向由校准器按侧自动镜像，故文案不分侧。
    """
    if str(side).lower() == "right":
        title = L("指根 - 水平左转", "Root - Yaw Left")
        instruction = L(
            "回到水平手姿，整只手向左转 90°，使指尖指向身体中线。",
            "Return to a level hand, then turn the whole hand 90 degrees "
            "to the left so the fingertips point toward your body's midline.")
    else:
        title = L("指根 - 水平右转", "Root - Yaw Right")
        instruction = L(
            "回到水平手姿，整只手向右转 90°，使指尖指向身体中线。",
            "Return to a level hand, then turn the whole hand 90 degrees "
            "to the right so the fingertips point toward your body's midline.")
    return CalibrationStep(
        title, instruction,
        L("保持掌心水平。俯视时转向身体中线。",
          "Keep the palm horizontal. Viewed from above, the turn is toward "
          "the body's midline."),
        L("采集姿势", "Capture Pose"), "root", MoCapCalibrateRootType.YAW)


def calibration_steps(side: str, workflow: str = "simplified",
                      include_return_open: bool = False,
                      include_parallel_adduct: bool = True) -> tuple[CalibrationStep, ...]:
    """Guided calibration steps; the root yaw step is per-side (palm-facing grip)."""
    yaw = _yaw_step(side)
    full = (
        CalibrationStep(
            L("指根 - 水平", "Root - Level"),
            L("手背朝上平放，与地面平行。",
              "Lay the hand flat with the back of the hand facing up, "
              "parallel to the ground."),
            L("保持手完全静止，程序将平均 30 帧 IMU 数据。",
              "Keep the hand completely still while 30 IMU frames are averaged."),
            L("采集姿势", "Capture Pose"), "root", MoCapCalibrateRootType.HORIZONTAL),
        CalibrationStep(
            L("指根 - 指尖朝上", "Root - Fingertips Up"),
            L("保持手掌平放，整只手旋转直到指尖竖直朝上。",
              "Keep the hand flat and rotate the whole hand until the "
              "fingertips point straight up."),
            L("保持相同手型，只改变整只手的朝向。",
              "Keep the same hand shape. Change only the whole-hand orientation."),
            L("采集姿势", "Capture Pose"), "root", MoCapCalibrateRootType.VERTICAL_UP),
        CalibrationStep(
            L("指根 - 指尖朝下", "Root - Fingertips Down"),
            L("保持手掌平放，整只手旋转直到指尖竖直朝下。",
              "Keep the hand flat and rotate the whole hand until the "
              "fingertips point straight down."),
            L("保持相同手型并完全静止。",
              "Keep the same hand shape and hold completely still."),
            L("采集姿势", "Capture Pose"), "root", MoCapCalibrateRootType.VERTICAL_DOWN),
        CalibrationStep(
            L("指根 - 侧翻（拇指朝上）", "Root - Roll (Thumb Up)"),
            L("手平放，绕手腕到指尖的轴旋转 90°，使拇指朝上。",
              "Lay the hand flat, then turn the whole hand 90 degrees about "
              "the wrist-to-fingertip axis so the thumb points up."),
            L("左右手物理翻转方向相反，模型会自动镜像。",
              "Left and right hands roll in opposite physical directions; "
              "the model mirrors automatically."),
            L("采集姿势", "Capture Pose"), "root", MoCapCalibrateRootType.ROLL),
        yaw,
        CalibrationStep(
            L("计算指根标定", "Compute Root Calibration"),
            L("此计算无需任何姿势。", "No pose is required for this calculation."),
            L("已采集的五个朝向用于定义腕部参考坐标系。",
              "The five captured orientations define the wrist reference frame."),
            L("计算", "Compute"), "root", MoCapCalibrateRootType.CALC),
        CalibrationStep(
            L("安装 - 张开手掌", "Installation - Open Hand"),
            L("掌心向下，五指自然张开。",
              "Lay the palm down and spread all five fingers naturally."),
            L("保持每根手指静止，以采集固定的 IMU 安装偏移。",
              "Keep every finger still while the fixed IMU mounting offsets "
              "are captured."),
            L("采集姿势", "Capture Pose"), "installation",
            MoCapCalibrateInstallationType.POSE_0),
        CalibrationStep(
            L("计算安装标定", "Compute Installation Calibration"),
            L("此计算无需任何姿势。", "No pose is required for this calculation."),
            L("开掌采集用于确定每个 IMU 的固定安装偏移。",
              "The open-hand capture determines the fixed mounting offset of "
              "each IMU."),
            L("计算", "Compute"), "installation", MoCapCalibrateInstallationType.CALC),
        CalibrationStep(
            L("接触 - 拇指对食指", "Contact - Thumb to Index"),
            L("拇指指尖轻触食指指尖。",
              "Touch the thumb tip lightly to the index fingertip."),
            L("采集过程中不要按压、交叉或移动手指。",
              "Do not press, cross, or move the fingers during the capture."),
            L("采集接触", "Capture Contact"), "shape", MoCapCalibrateShapeType.INDEX),
        CalibrationStep(
            L("接触 - 拇指对中指", "Contact - Thumb to Middle"),
            L("拇指指尖轻触中指指尖。",
              "Touch the thumb tip lightly to the middle fingertip."),
            L("放松其他手指并保持接触完全静止。",
              "Relax the other fingers and hold the contact completely still."),
            L("采集接触", "Capture Contact"), "shape", MoCapCalibrateShapeType.MIDDLE),
        CalibrationStep(
            L("接触 - 拇指对无名指", "Contact - Thumb to Ring"),
            L("拇指指尖轻触无名指指尖。",
              "Touch the thumb tip lightly to the ring fingertip."),
            L("不要交叉手指，保持接触完全静止。",
              "Do not cross the fingers. Hold the contact completely still."),
            L("采集接触", "Capture Contact"), "shape", MoCapCalibrateShapeType.RING),
        CalibrationStep(
            L("接触 - 拇指对小指", "Contact - Thumb to Little"),
            L("拇指指尖轻触小指指尖。",
              "Touch the thumb tip lightly to the little fingertip."),
            L("保持轻触并让手保持静止。",
              "Maintain light fingertip contact and keep the hand still."),
            L("采集接触", "Capture Contact"), "shape", MoCapCalibrateShapeType.LITTLE),
        CalibrationStep(
            L("计算精细标定", "Compute Fine Calibration"),
            L("此计算无需任何姿势。", "No pose is required for this calculation."),
            L("四次指尖接触被拟合为 IMU 驱动的位置约束。",
              "The four fingertip contacts are fitted as IMU-driven position "
              "constraints."),
            L("计算", "Compute"), "shape", MoCapCalibrateShapeType.CALC),
        CalibrationStep(
            L("并指贴合 - 四指伸直并拢", "Adduction - Fingers Together"),
            L("四指伸直并拢，指缝贴合，拇指自然放松。",
              "Straighten and bring the four fingers together so the sides touch. "
              "Relax the thumb."),
            L("保持并拢伸直并静止。采集后自动计算该手的并指补偿。",
              "Hold the straight, adducted pose still. This hand's adduct offsets "
              "are calculated after the capture."),
            L("采集并计算", "Capture and Compute"), "adduct", "capture",
            preview_path="dual_parallel_adduct.png"),
        CalibrationStep(
            L("握拳标定 - 四指弯曲", "Fist Calibration - Four-Finger Curl"),
            L("四指（食/中/无名/小指）弯曲握拳，拇指自然放松、不参与。",
              "Curl the four fingers (index/middle/ring/little) into a fist; "
              "relax the thumb and leave it out."),
            L("四指逐节弯曲到底、不要横向张开或扭动。保持静止，采集结束后自动计算。",
              "Curl each finger fully without spreading or twisting them "
              "sideways. Hold still; calculation follows capture automatically."),
            L("采集并计算", "Capture and Compute"), "fist", MoCapCalibrateFistType.CAPTURE),
        CalibrationStep(
            L("返回平展验证", "Return-Open Verification"),
            L("松开握拳，保持与安装标定时相同的手掌和手腕朝向，自然平放手掌。",
              "Release the fist and rest the hand naturally in the same open "
              "pose and hand/wrist orientation used for installation calibration."),
            L("不要强行掰直手指。保持静止进行平展验证，也可跳过并保存为未验证。",
              "Do not force the fingers straight. Hold still; this independent "
              "open-hand check may be skipped; the result remains unverified."),
            L("采集并验证", "Capture and Verify"), "shape", MoCapCalibrateShapeType.VERIFY_OPEN),
    )
    numbered = []
    preview = 0
    for step in full:
        if step.preview_path:
            numbered.append(step)
        else:
            numbered.append(replace(step, preview_index=preview))
            preview += 1
    full = tuple(numbered)
    if workflow not in ("full", "simplified"):
        raise ValueError(f"Unknown calibration workflow: {workflow}")
    level = replace(full[0],
        instruction=L("手背朝上，五指伸直自然张开，手掌平展并与地面平行。",
                      "With the back of the hand up, straighten and naturally spread all five fingers; keep the hand flat and level."),
        hold=L("保持整只手和每根手指静止，采集全部 16 个 IMU。",
               "Keep the whole hand and every finger still while all 16 IMUs are captured."))
    compute = replace(full[5],
        title=L("计算指根与安装标定", "Compute Root and Installation Calibration"),
        hold=L("使用平展和指尖朝上数据计算指根及安装标定。",
               "Use the level and fingertips-up captures to compute root and installation calibration."))
    selected = (level, full[1], compute, *full[8:15])
    steps = selected + ((full[15],) if include_return_open else ())
    if workflow == "full":
        steps = full
    if not include_parallel_adduct:
        steps = tuple(step for step in steps if step.flow != "adduct")
    return steps


# Root turns in guided order.  Each entry maps a capture trigger to the hand
# state machine's stored pose attribute and ready-flag key, plus the short
# label used by the live angle readout.
_ROOT_POSE_READOUT = (
    (MoCapCalibrateRootType.VERTICAL_UP, "vertical_up", "Up"),
    (MoCapCalibrateRootType.VERTICAL_DOWN, "vertical_down", "Down"),
    (MoCapCalibrateRootType.ROLL, "roll", "Roll"),
    (MoCapCalibrateRootType.YAW, "yaw", "Yaw"),
)

# Solver bands, mirrored in the readout colors.  Raw2MANOCalibrator skips a
# root pose rotated less than 20 deg or more than 160 deg from the Level
# capture, warns beyond the shared limit from the 90 deg target, and requires at least
# three valid poses at CALC time.
_ROOT_ANGLE_SKIP_LO_DEG = 20.0
_ROOT_ANGLE_SKIP_HI_DEG = 160.0
_ROOT_ANGLE_TARGET_DEG = 90.0
_ROOT_ANGLE_WARN_OFF_DEG = ROOT_POSE_ANGLE_WARN_OFF_DEG
_ROOT_ANGLE_GOOD_BAND_DEG = ROOT_POSE_ANGLE_TOLERANCE_DEG

# A root-pose capture is the mean of 30 static IMU frames.  The live readout
# must use the same kind of value: a single just-arrived quaternion can still
# describe the turn that the user has finished, rather than the pose they are
# holding.  At the normal 80 Hz stream rate this is about 0.375 seconds.
_LIVE_ROOT_ANGLE_WINDOW_FRAMES = 30

# These are deliberately the same labelled axes used by
# Raw2MANOCalibrator.  A 90-degree magnitude alone is insufficient: the
# rotation must also be about the axis required by this step.
_ROOT_AXIS_TARGETS = {
    "z_rot_pose_1": (np.array([0.0, 0.0, 1.0]), -np.pi / 2),
    "z_rot_pose_2": (np.array([0.0, 0.0, 1.0]), +np.pi / 2),
    "roll_pose": (np.array([1.0, 0.0, 0.0]), -np.pi / 2),
    "yaw_pose": (np.array([0.0, 1.0, 0.0]), -np.pi / 2),
}


def root_axis_residuals(base, poses: dict[str, R | None], side: str) -> dict | None:
    """Fit the wizard poses exactly as root calibration does, for live QA.

    The returned values are axis errors, not angle-to-90 errors.  It becomes
    useful as soon as three independent labelled rotations are available
    (during Roll and Yaw, and on the Compute step).
    """
    measured, target, weights, used = [], [], [], []
    base_root = base[0]
    for name, (axis, angle) in _ROOT_AXIS_TARGETS.items():
        pose = poses.get(name)
        if pose is None:
            continue
        expected_angle = angle
        if side == "left" and name == "roll_pose":
            expected_angle = -expected_angle
        if side == "right" and name == "yaw_pose":
            # The right-hand wizard captures the mirrored, left-turn yaw.
            expected_angle = -expected_angle
        rel = pose[0] * base_root.inv()
        rotvec = rel.as_rotvec()
        rotation_angle = float(np.linalg.norm(rotvec))
        if not np.radians(20.0) < rotation_angle < np.radians(160.0):
            continue
        measured.append(rotvec / rotation_angle)
        target.append(axis * np.sign(expected_angle))
        weights.append(np.sin(rotation_angle))
        used.append(name)
    if len(used) < 3:
        return None
    measured_matrix = np.asarray(measured).T
    target_matrix = np.asarray(target).T
    u, _, vt = np.linalg.svd(
        measured_matrix @ np.diag(np.asarray(weights)) @ target_matrix.T)
    determinant = np.sign(np.linalg.det(u @ vt))
    transform = u @ np.diag([1.0, 1.0, determinant]) @ vt
    residual = np.degrees(np.arccos(np.clip(
        np.sum(measured_matrix * (transform @ target_matrix), axis=0), -1.0, 1.0)))
    return {
        "per_pose_deg": {name: float(value) for name, value in zip(used, residual)},
        "max_deg": float(residual.max()),
    }


def vertical_pair_impossibility(base, up_pose: R | None,
                                down_pose: R | None) -> dict | None:
    """Return a proof that the Up/Down pair alone cannot pass the axis residual gate.

    Up and Down represent opposite rotations about the same physical axis. If
    their measured axes differ by ``d`` from being antiparallel, even the best
    possible root frame must miss at least one of them by ``d / 2``.  Thus
    ``d > 2 * ROOT_AXIS_RESIDUAL_LIMIT_DEG`` makes the maximum-residual requirement impossible,
    irrespective of any later Roll/Yaw capture.
    """
    if base is None or up_pose is None or down_pose is None:
        return None
    base_root = base[0]
    up = (up_pose[0] * base_root.inv()).as_rotvec()
    down = (down_pose[0] * base_root.inv()).as_rotvec()
    up_norm = float(np.linalg.norm(up))
    down_norm = float(np.linalg.norm(down))
    if not (np.radians(20.0) < up_norm < np.radians(160.0)
            and np.radians(20.0) < down_norm < np.radians(160.0)):
        return None
    anti_parallel_error = float(np.degrees(np.arccos(np.clip(
        np.dot(up / up_norm, -down / down_norm), -1.0, 1.0))))
    unavoidable_residual = anti_parallel_error * 0.5
    return {
        "axis_mismatch_deg": anti_parallel_error,
        "minimum_possible_max_residual_deg": unavoidable_residual,
        "restart_required": unavoidable_residual > ROOT_AXIS_RESIDUAL_LIMIT_DEG,
    }

# Auto-capture: a step must hold its "ready" conditions (motion RMS below the
# threshold and, for root poses, the live angle inside the good band) for this
# long before the capture fires, so a brief accidental pass cannot trigger it.
_AUTO_STABLE_DURATION_S = STABLE_HOLD_S
# Give the operator time to read each new pose before testing its readiness.
# This is separate from the continuous stable hold required for auto-capture.
_POSE_PRESENTATION_DURATION_S = 1.0
# A failed compute step is retried on this cooldown (not every tick) so a
# rejected solver run cannot spin into a tight auto-capture loop.
_AUTO_COMPUTE_RETRY_S = 2.0
# A capture step needs at least this many buffered frames before the motion
# RMS reading is trustworthy (compute_motion_rms returns 0.0 while the buffer
# warms up, which would otherwise look like a perfectly still hand).
_AUTO_MIN_FRAMES = MOTION_WINDOW_FRAMES
_CALIBRATION_COMPUTE_LOCK = threading.Lock()


def _operation_status(activity):
    return {
        "capture": ("正在采集，请保持当前姿势…", "Capturing; hold the current pose..."),
        "compute": ("正在计算，使用已采样本，无需保持姿势…",
                    "Computing from captured samples; no pose required..."),
    }.get(activity, ("正在处理…", "Working..."))


def _combined_activity(activities):
    activities = set(activities)
    # A faster hand's solve must not tell a still-sampling partner to relax.
    return 'capture' if 'capture' in activities else 'compute' if 'compute' in activities else None

_ANGLE_COLORS = {
    "ok": (105, 220, 120),
    "weak": (235, 200, 90),
    "off": (240, 150, 80),
    "skip": (255, 95, 95),
    "muted": (145, 170, 195),
}


def _root_angle_labels() -> dict[str, str]:
    return {
        "vertical_up": L("上", "Up"),
        "vertical_down": L("下", "Down"),
        "roll": L("侧翻", "Roll"),
        "yaw": L("偏航", "Yaw"),
    }


def format_root_angle(snapshot: dict) -> tuple[str, tuple[int, int, int], str]:
    """Turn a root-angle snapshot into (readout, color, history) for the panel."""
    muted = _ANGLE_COLORS["muted"]
    labels = _root_angle_labels()
    captured_parts = [
        f"{labels[name]} {snapshot['captured'][name]:.0f}"
        if snapshot["captured"][name] is not None
        else f"{labels[name]} --"
        for name in ("vertical_up", "vertical_down", "roll", "yaw")
    ]
    history = L("已采集：", "Captured: ") + "  |  ".join(captured_parts)

    if not snapshot["base_ready"]:
        return (
            L("请先采集水平姿势；它将作为实时角度读数的 0° 基准。",
              "Capture the Level pose first; it becomes the 0 deg reference "
              "for the live angle readout."),
            muted, history)

    if snapshot["is_calc"]:
        values = [v for v in snapshot["captured"].values() if v is not None]
        valid = [
            v for v in values
            if _ROOT_ANGLE_SKIP_LO_DEG < v < _ROOT_ANGLE_SKIP_HI_DEG]
        off_target = [
            v for v in valid
            if abs(v - _ROOT_ANGLE_TARGET_DEG) > _ROOT_ANGLE_WARN_OFF_DEG]
        if len(valid) < 3:
            color, verdict = _ANGLE_COLORS["skip"], (
                L("仅 {n}/{m} 个姿势位于 {lo:.0f}-{hi:.0f}° 窗口内；至少需要 3 个。",
                  "only {n} of {m} poses are inside the {lo:.0f}-{hi:.0f} deg "
                  "window; at least 3 are required").format(
                      n=len(valid), m=len(values),
                      lo=_ROOT_ANGLE_SKIP_LO_DEG, hi=_ROOT_ANGLE_SKIP_HI_DEG))
        elif off_target:
            color, verdict = _ANGLE_COLORS["off"], (
                L("{n} 个姿势偏离 {target:.0f}° 超过 {off:.0f}°；结果可通过但精度下降（含警告）。",
                  "{n} pose(s) deviate more than {off:.0f} deg from "
                  "{target:.0f} deg; the result passes with a warning but "
                  "accuracy is reduced").format(
                      n=len(off_target), off=_ROOT_ANGLE_WARN_OFF_DEG,
                      target=_ROOT_ANGLE_TARGET_DEG))
        else:
            color, verdict = _ANGLE_COLORS["ok"], (
                L("所有已采集姿势都接近 {target:.0f}°。",
                  "all captured poses are near {target:.0f} deg").format(
                      target=_ROOT_ANGLE_TARGET_DEG))
        axis_report = snapshot.get("axis_report")
        if axis_report is not None:
            axis_max = float(axis_report["max_deg"])
            axis_detail = " / ".join(
                f"{_root_angle_labels().get(name, name)} {value:.0f}°"
                for name, value in axis_report["per_pose_deg"].items())
            verdict += L(
                " 轴一致性 {value:.1f}°（{detail}，限值 {limit:.0f}°）。",
                " Axis consistency {value:.1f} deg ({detail}; limit {limit:.0f} deg)."
            ).format(value=axis_max, detail=axis_detail, limit=ROOT_AXIS_RESIDUAL_LIMIT_DEG)
            if axis_max > ROOT_AXIS_RESIDUAL_LIMIT_DEG:
                color = _ANGLE_COLORS["skip"]
        restart_report = snapshot.get("restart_report")
        if restart_report is not None and restart_report["restart_required"]:
            color = _ANGLE_COLORS["skip"]
            verdict += L(
                " 上/下两步已保证无法通过；请点击“开始新标定”重新标定。",
                " The Up/Down pair cannot pass; click Start New Calibration to restart."
            )
        return (L("计算前请复核：{verdict}",
                  "Review before computing: {verdict}.").format(verdict=verdict),
                color, history)

    live = snapshot["live_angle_deg"]
    if live is None:
        return (
            L("腕部 IMU 信号丢失。请检查手套连接并保持静止。",
              "Wrist IMU signal lost. Check the glove connection and hold still."),
            _ANGLE_COLORS["skip"], history)

    sample_count = int(snapshot.get("live_sample_count", 0))
    live_rms = snapshot.get("live_motion_rms_deg")
    axis_report = snapshot.get("axis_report")
    restart_report = snapshot.get("restart_report")
    averaging_note = L(
        "（最近 {n} 帧均值）",
        " (mean of the latest {n} frames)").format(n=sample_count)
    moving_note = ""
    if live_rms is not None and live_rms > 6.0:
        moving_note = L(
            "；手仍在运动（RMS {rms:.1f}°），请停稳后再判断/采集",
            "; hand is still moving (RMS {rms:.1f} deg); hold still before judging or capturing"
        ).format(rms=live_rms)
    axis_note = ""
    if axis_report is not None:
        axis_max = float(axis_report["max_deg"])
        detail = " / ".join(
            f"{_root_angle_labels().get(name, name)} {value:.0f}°"
            for name, value in axis_report["per_pose_deg"].items())
        axis_note = L(
            "；轴一致性 {value:.1f}°（{detail}，限值 {limit:.0f}°）",
            "; axis consistency {value:.1f} deg ({detail}; limit {limit:.0f} deg)"
        ).format(value=axis_max, detail=detail, limit=ROOT_AXIS_RESIDUAL_LIMIT_DEG)
    restart_note = ""
    if restart_report is not None and restart_report["restart_required"]:
        restart_note = L(
            "；上/下两步的旋转轴相差 {mismatch:.1f}°，最终残差至少为 "
            "{minimum:.1f}°，请点击“开始新标定”重新标定",
            "; the Up/Down axes differ by {mismatch:.1f} deg, so final residual "
            "must be at least {minimum:.1f} deg. Click Start New Calibration to restart"
        ).format(
            mismatch=restart_report["axis_mismatch_deg"],
            minimum=restart_report["minimum_possible_max_residual_deg"],
        )

    if snapshot["target_deg"] == 0.0:
        # Re-capturing Level: the stored base is the original capture.
        if live < ROOT_LEVEL_ANGLE_TOLERANCE_DEG:
            color, verdict = _ANGLE_COLORS["ok"], (
                L("接近原始水平采集", "close to the original Level capture"))
        elif live < ROOT_POSE_ANGLE_WARN_OFF_DEG:
            color, verdict = _ANGLE_COLORS["weak"], (
                L("与原始水平采集略有偏差；仅在有意修正时重新采集",
                  "somewhat off the original Level capture; re-capture only "
                  "when correcting it intentionally"))
        else:
            color, verdict = _ANGLE_COLORS["skip"], (
                L("与原始水平采集偏差较大；重新采集将替换 0° 基准",
                  "far from the original Level capture; re-capturing replaces "
                  "the 0 deg reference"))
        return (L("相对水平的稳定旋转：{live:.0f}°{average} - {verdict}{moving}。",
                  "Stable rotation from Level: {live:.0f} deg{average} - {verdict}{moving}.").format(
                      live=live, average=averaging_note, verdict=verdict,
                      moving=moving_note), color, history)

    if live < _ROOT_ANGLE_SKIP_LO_DEG or live > _ROOT_ANGLE_SKIP_HI_DEG:
        color, verdict = _ANGLE_COLORS["skip"], (
            L("超出 {lo:.0f}-{hi:.0f}°；求解器将跳过此姿势",
              "outside {lo:.0f}-{hi:.0f} deg; the solver would SKIP this pose")
            .format(lo=_ROOT_ANGLE_SKIP_LO_DEG, hi=_ROOT_ANGLE_SKIP_HI_DEG))
    elif abs(live - _ROOT_ANGLE_TARGET_DEG) > _ROOT_ANGLE_WARN_OFF_DEG:
        color, verdict = _ANGLE_COLORS["off"], (
            L("偏离目标超过 {off:.0f}°；精度警告",
              "more than {off:.0f} deg from the target; accuracy warning")
            .format(off=_ROOT_ANGLE_WARN_OFF_DEG))
    elif abs(live - _ROOT_ANGLE_TARGET_DEG) > _ROOT_ANGLE_GOOD_BAND_DEG:
        color, verdict = _ANGLE_COLORS["weak"], (
            L("略微偏离目标；请靠近 {target:.0f}°",
              "slightly off target; move closer to {target:.0f} deg")
            .format(target=_ROOT_ANGLE_TARGET_DEG))
    else:
        color, verdict = _ANGLE_COLORS["ok"], L("处于良好区间", "in the good band")
    if axis_report is not None and float(axis_report["max_deg"]) > ROOT_AXIS_RESIDUAL_LIMIT_DEG:
        color = _ANGLE_COLORS["skip"]
        verdict = L("转角接近目标，但旋转轴不一致；请调整动作方向",
                    "angle is near target, but the rotation axis is inconsistent; adjust the motion direction")
    direction = snapshot.get("orientation_state")
    if direction is not None and (snapshot.get("confirmed_wrist")
                                  or snapshot.get("direction_required")):
        correction = direction.get("correction_deg")
        if not direction["reference_ready"] or correction is None:
            color = _ANGLE_COLORS["off"]
            verdict = direction["message"]
        elif np.linalg.norm(correction) > _ROOT_ANGLE_GOOD_BAND_DEG + 1e-9:
            color = _ANGLE_COLORS["off"]
            verdict = L("三维朝向仍偏差 {value:.1f}°；请按 XYZ 箭头调整",
                        "3D orientation is still {value:.1f} deg off; follow the XYZ arrows").format(
                            value=float(np.linalg.norm(correction)))
    if restart_note:
        color = _ANGLE_COLORS["skip"]
        verdict = L("当前根标定不可能通过", "this root calibration cannot pass")
    return (
        L("相对水平的稳定旋转：{live:.0f}°{average}（目标 {target:.0f}°）- {verdict}{axis}{restart}{moving}。",
          "Stable rotation from Level: {live:.0f} deg{average} "
          "(target {target:.0f} deg) - {verdict}{axis}{restart}{moving}.").format(
              live=live, average=averaging_note, target=_ROOT_ANGLE_TARGET_DEG,
              verdict=verdict, axis=axis_note, restart=restart_note,
              moving=moving_note),
        color, history)


def validate_hand2mm_runtime(path: Path | None = None) -> dict:
    # The HAND2mm local runtime is hardcoded to hand_pinky_plus_2mm
    # (see algorithm/protected/pc/runtime_backend.py); external JSON is no longer read.
    return {
        "schema": "stm32-imu-usb-local-runtime-override",
        "schema_version": 1,
        "local_only": True,
        "backend": "hand_pinky_plus_2mm",
        "pinky_extra_length_mm": 2.0,
    }


def glove_link_label(port) -> str:
    """Return the user-facing transport tag for one connected glove port."""

    return (L("蓝牙", "BT") if link_kind_of(port) == "bluetooth"
            else L("USB", "USB"))


def _join_list(items: list[str]) -> str:
    """Join device names with the separator the current language reads with."""
    return ("、" if not is_en() else ", ").join(items)


def detected_glove_options() -> list[tuple[str, str, str]]:
    """Return ``(label, USB serial, COM port)`` for each connected STM32 glove.

    Bluetooth dongle ports are listed alongside wired gloves, tagged so the
    user can tell which transport a device will be opened over.  The serial
    reported for a dongle is the dongle's own, which is what the registry and
    the calibration bindings persist for that side.

    The COM port travels with the option because the panel keeps its connected
    gloves keyed by port: it is the one identity that is stable while a glove
    is open, and it is what "do not list this one twice" has to compare.
    """
    options = []
    for port in list_matching_ports():
        serial_number = str(port.serial_number or "").strip().upper()
        if not serial_number:
            continue
        label = (
            f"[{glove_link_label(port)}] {serial_number} | {port.device} | "
            f"{port.location or 'unknown location'}")
        options.append((label, serial_number, str(port.device)))
    return options


def detected_glove_port(serial_number: str) -> str | None:
    """Return the current COM port for a detected USB serial number.

    Calibration used to resolve the port only through ``glove_devices.json``.
    That is intentionally persistent, but it can be stale after replacing or
    reflashing a board.  The device combo already shows the live serial list,
    so the Connect action can safely use the user's selected device without
    silently rewriting the left/right binding.
    """

    wanted = str(serial_number or "").strip().upper()
    if not wanted:
        return None
    for port in list_matching_ports():
        if str(port.serial_number or "").strip().upper() == wanted:
            return str(port.device)
    return None


def hand_side_label(side: str | None) -> str:
    """The user-facing name of a hand, from the firmware's own report.

    ``None`` is not dressed up as a guess: firmware that names no hand says so,
    because the calibration that follows is only correct for the hand it ran on.
    """
    if side == "left":
        return L("左手", "left")
    if side == "right":
        return L("右手", "right")
    return L("手型未标明", "hand not named")


def glove_transport_label(com_port: str) -> str:
    """USB / 蓝牙 for a COM port, read from the live enumeration.

    Returns ``""`` when the port is not listed right now.  A glove that is open
    but no longer enumerated has no transport that can honestly be named, and an
    empty tag is better than a made-up ``USB``.
    """
    wanted = str(com_port or "").strip().upper()
    if not wanted:
        return ""
    for port in list_matching_ports():
        if str(port.device or "").strip().upper() == wanted:
            return glove_link_label(port)
    return ""


def classify_glove_set(gloves: list[tuple[str, str | None]]) -> dict:
    """Decide which calibration mode the connected gloves add up to.

    ``gloves`` is ``[(port, firmware_side), ...]`` in connection order, where
    ``firmware_side`` is the hand the glove's own firmware names (``"left"`` /
    ``"right"``) or ``None`` when it names none.  Two gloves form a dual-hand
    pair only when both name a *different* hand: an unnamed glove cannot be
    shown to complete a pair, and two gloves naming the same hand never can.
    A lone glove is always single-hand.  The registry is deliberately not
    consulted -- it records what was plugged in before, not what is now.

    Returns ``mode`` (``"none"`` / ``"single"`` / ``"dual"``), ``pair`` (the
    left/right ports when dual), ``duplicates`` (ports naming a hand that
    another port also names) and ``unnamed`` (ports naming no hand at all).
    """
    unnamed = [port for port, side in gloves if side is None]
    if len(gloves) < 2:
        return {
            "mode": "single" if gloves else "none",
            "pair": None,
            "duplicates": [],
            "unnamed": unnamed,
        }
    first, second = gloves[0], gloves[1]
    if not unnamed and first[1] != second[1]:
        return {
            "mode": "dual",
            "pair": {
                "left": first[0] if first[1] == "left" else second[0],
                "right": first[0] if first[1] == "right" else second[0],
            },
            "duplicates": [],
            "unnamed": [],
        }
    return {
        "mode": "single",
        "pair": None,
        "duplicates": ([port for port, side in gloves if side == first[1]]
                       if first[1] is not None else []),
        "unnamed": unnamed,
    }


def glove_serial_bindings(registry: Path) -> dict[str, list[str]]:
    payload = load_device_registry(registry)
    return {side: payload[side]["usb_serials"] for side in ("left", "right")}


def clear_glove_bindings(registry: Path) -> Path:
    return _clear_registry_bindings(registry)


def format_glove_bindings(bindings: dict[str, list[str]]) -> str:
    return ", ".join(
        f"{side}={','.join(serials) if serials else '-'}"
        for side, serials in bindings.items())


def write_calibration_outputs(paths: dict[str, Path], payloads: dict[str, dict],
                              force: bool = False) -> dict[str, Path]:
    """Stage every payload and restore the prior files if publication fails."""
    outputs = {side: Path(path).resolve() for side, path in paths.items()}
    if len(set(outputs.values())) != len(outputs):
        raise ValueError("Calibration outputs must use distinct paths")
    for output in outputs.values():
        if output.exists():
            if not output.is_file():
                raise IsADirectoryError(f"Calibration output is not a file: {output}")
            if not force:
                raise FileExistsError(
                    f"Calibration file already exists: {output}. "
                    "Choose another path or enable replacement.")

    temporaries: set[Path] = set()
    staged: dict[Path, Path] = {}
    backups: dict[Path, Path] = {}
    published: set[Path] = set()
    try:
        for side, output in outputs.items():
            output.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent,
                                    prefix=f".{output.name}.", suffix=".tmp",
                                    delete=False) as stream:
                temporary = Path(stream.name)
                temporaries.add(temporary)
                staged[output] = temporary
                json.dump(payloads[side], stream, indent=2, ensure_ascii=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())

        for output, temporary in staged.items():
            if output.exists():
                if not force:
                    raise FileExistsError(f"Calibration file already exists: {output}")
                if not output.is_file():
                    raise IsADirectoryError(f"Calibration output is not a file: {output}")
                with NamedTemporaryFile(dir=output.parent, prefix=f".{output.name}.",
                                        suffix=".bak", delete=False) as stream:
                    backup = Path(stream.name)
                    temporaries.add(backup)
                os.replace(output, backup)
                backups[output] = backup
            os.replace(temporary, output)
            published.add(output)
    except Exception as exc:
        rollback_errors = []
        for output in reversed(tuple(outputs.values())):
            backup = backups.get(output)
            try:
                if backup is not None:
                    os.replace(backup, output)
                elif output in published:
                    output.unlink()
            except OSError as rollback_error:
                if backup is not None:
                    temporaries.discard(backup)
                location = f" (original kept at {backup})" if backup is not None else ""
                rollback_errors.append(f"{output}{location}: {rollback_error}")
        if rollback_errors:
            raise RuntimeError(
                f"Calibration save failed: {exc}. Rollback failed for "
                + "\n".join(rollback_errors)) from exc
        raise
    finally:
        for temporary in temporaries:
            try:
                temporary.unlink(missing_ok=True)
            except OSError as cleanup_error:
                print(f"Could not remove temporary calibration file {temporary}: {cleanup_error}",
                      file=sys.stderr)
    return outputs


def write_calibration_output(path: Path, payload: dict, force: bool = False) -> Path:
    return write_calibration_outputs({"hand": path}, {"hand": payload}, force)["hand"]


def calibration_output_with_name(current_output: Path, filename: str) -> Path:
    value = str(filename or "").strip()
    if not value:
        raise ValueError(L("JSON 文件名不能为空。", "JSON file name must not be empty."))
    if "/" in value or "\\" in value or Path(value).name != value:
        raise ValueError(L("JSON 文件名不能包含目录路径。",
                           "JSON file name must not contain a directory path."))
    if not value.lower().endswith(".json"):
        value += ".json"
    if value in {".json", "..json"}:
        raise ValueError(L("JSON 文件名无效。", "JSON file name is invalid."))
    return Path(current_output).parent / value


def _record_calibration_failure(controller, stage, message, exc_info=None):
    recorder = getattr(controller, "_diagnostic_recorder", None)
    if recorder is not None:
        try:
            from common.calibration_workflow import step_id
            index = getattr(controller, "current_step", None)
            if index is None and getattr(controller, "hands", None):
                index = min(hand.current_step for hand in controller.hands.values())
            steps = getattr(controller, "_steps", ())
            step = steps[index] if isinstance(index, int) and 0 <= index < len(steps) else None
            recorder.offer_error(stage, message, exc_info=exc_info,
                                 side=getattr(controller, "side", None),
                                 step=step_id(step.flow, step.trigger) if step else None)
        except Exception:
            pass  # Diagnostics must never disrupt calibration.


class CalibrationController:
    """Own the existing HAND calibration engine while the Qt window stays responsive.

    User-facing strings are stored as ``(zh, en)`` pairs and resolved via
    ``L(*pair)`` in ``snapshot()`` so an in-flight status follows a language
    switch immediately instead of leaving stale text behind.
    """

    def __init__(self, args):
        self.args = args
        self.side = args.side
        # 固件版本号识别出的固定手型；None 表示未锁定（用户可自由选）。
        self.locked_side: str | None = None
        # 单手套连接时若版本号手型与所选不一致，自动纠正；双手套模式关闭。
        self.auto_correct_side = True
        self._steps = calibration_steps(self.side, getattr(self.args, "calibration_workflow", "simplified"),
                                        getattr(self.args, "include_return_open", False),
                                        getattr(self.args, "include_parallel_adduct", True))
        self.backend: ImuCalibrationCLI | None = None
        self.output = self._default_output(args.side)
        self.connected = False
        self.session_started = False
        self.current_step = 0
        self.completed_steps: set[int] = set()
        self.skipped_steps: set[int] = set()
        self._single_step = False
        self._repair_queue: list[str] = []
        self._repair_fist_completed = False
        self._failed_steps: set[str] = set()
        self._direct_repair = False
        self._failure_tracking = False
        self.busy = False
        self._activity = None
        self.saved_path: Path | None = None
        self._status = (
            "连接 STM32 手套；左右手由固件版本号自动识别。",
            "Connect the STM32 glove; the hand side is read from its "
            "firmware version.")
        self._error = ("", "")
        self._device_text = ("未连接", "Not connected")
        self._imu_text = ("IMU 就绪：0 / 16", "IMUs ready: 0 / 16")
        self._motion_text = ("运动 RMS：--", "Motion RMS: --")
        self.stream_fps = 0.0
        self.auto_capture = True
        self.rms_threshold = DEFAULT_STABLE_RMS_DEG
        self._total_rms = 0.0
        self._worst_rms = 0.0
        self._auto_stable_since: float | None = None
        self._auto_last_step = -1
        self._auto_status = ("", "")
        self._pose_presented_step: int | None = None
        self._pose_displayed_step: int | None = None
        self._pose_presented_at: float | None = None
        self._live_root_counter = -1
        self._live_root_updated_at = 0.0
        self._guidance_tick = None
        self._guidance_tick_active = False
        self._guidance_tick_blocked = False
        self.replace_output = bool(args.force)
        self._worker: threading.Thread | None = None
        self._lock = threading.RLock()
        self._compute_lock = threading.RLock()
        self._health_time = time.monotonic()
        self._health_count = 0

    @property
    def step(self) -> CalibrationStep:
        return self._steps[self.current_step]

    @property
    def progress(self) -> float:
        return len(self.completed_steps) / len(self._steps)

    @property
    def complete(self) -> bool:
        return (len(self.completed_steps) == len(self._steps)
                and not self._failed_steps and not self._repair_queue)

    def _default_output(self, side: str) -> Path:
        if self.args.out:
            return Path(self.args.out)
        default = default_out_path(side)
        output_dir = getattr(self.args, "output_dir", None)
        if output_dir:
            return Path(output_dir) / default.name
        return default

    def _backend_args(self, serial_port: str | None = None,
                      side: str | None = None):
        side = side or self.side
        config = self.args.config
        if config is None:
            config = PROJECT_ROOT / "config" / (
                "config_left.json" if side == "left" else "config.json")
        return argparse.Namespace(
            side=side,
            config=Path(config),
            registry=Path(self.args.registry),
            # A live device selected in the GUI takes precedence over the
            # persisted registry.  ``None`` retains the normal registry
            # lookup for command-line and non-GUI callers.
            serial_port=serial_port or self.args.serial_port,
            fps=self.args.fps,
            startup_timeout=self.args.startup_timeout,
            out=self.output,
            force=self.replace_output,
            check_stream=False,
            flow="all",
            # 连接阶段跳过 BNO055 冷启动静止稳定：GUI 的自动采集在每次采集
            # 前已有更严的 RMS 静止门控，连接只需串口 + 16 路 IMU 就绪。
            skip_settle=True,
            calibration_workflow=getattr(self.args, "calibration_workflow", "simplified"),
            include_return_open=getattr(self.args, "include_return_open", False),
        )

    def _boot_backend(self, serial_port: str | None = None) -> ImuCalibrationCLI:
        """Boot a backend, auto-correcting the hand side from the firmware version.

        The firmware encodes the hand side in a two-digit patch (1.2.91 = left,
        1.2.92 = right).  When the detected side disagrees with the selected
        one, single-hand mode reboots with the correct side; dual-hand mode
        raises so a swapped pair is surfaced rather than silently corrected.
        """
        side = self.side
        while True:
            backend = ImuCalibrationCLI(self._backend_args(serial_port, side))
            try:
                backend.boot()
            except Exception as exc:
                backend.shutdown()
                detail = str(exc).strip() or exc.__class__.__name__
                raise RuntimeError(L(
                    "无法启动健康的 16-IMU 数据流。请检查 USB 连接、设备手型分配与串口可用性。详情：{detail}",
                    "Could not start a healthy 16-IMU stream. Check USB connection, "
                    "device side assignment, and serial-port availability. "
                    "Details: {detail}").format(detail=detail)) from exc
            detected = firmware_hand_side(
                getattr(getattr(backend, "hand", None), "firmware_version", None)
                or "")
            with self._lock:
                if detected is not None and detected != side:
                    backend.shutdown()
                    if not self.auto_correct_side:
                        side_zh = "左" if detected == "left" else "右"
                        raise RuntimeError(L(
                            "该位置的手套固件识别为{side}手，与已分配的左右位置不符。请检查两只手套是否插反。",
                            "This glove's firmware identifies as the {side} hand, "
                            "which does not match its assigned side. Check whether "
                            "the two gloves are swapped.").format(side=side_zh))
                    # 用户选错手型：换成固件手型后重连一次。
                    side = detected
                    self.side = detected
                    self._steps = calibration_steps(detected, getattr(self.args, "calibration_workflow", "simplified"),
                                                    getattr(self.args, "include_return_open", False),
                                        getattr(self.args, "include_parallel_adduct", True))
                    self.output = self._default_output(detected)
                    self.locked_side = detected
                    continue
                self.locked_side = detected  # None 或识别出的手型
                return backend

    def snapshot(self) -> dict:
        with self._lock:
            backend = self.backend
            firmware_version = (
                getattr(getattr(backend, "hand", None), "firmware_version", None)
                if backend is not None else None)
            return {
                "side": self.side,
                "side_locked": self.locked_side is not None,
                "locked_side": self.locked_side,
                "output": str(self.output.resolve()),
                "connected": self.connected,
                "session_started": self.session_started,
                "current_step": self.current_step,
                "completed_steps": set(self.completed_steps),
                "skipped_steps": set(self.skipped_steps),
                "return_open_validation": ("skipped" if (self.complete and self._steps[-1].trigger != MoCapCalibrateShapeType.VERIFY_OPEN) or len(self._steps) - 1 in self.skipped_steps else "passed" if self._steps[-1].trigger == MoCapCalibrateShapeType.VERIFY_OPEN and len(self._steps) - 1 in self.completed_steps else "unverified"),
                "busy": self.busy,
                "activity": getattr(self, "_activity", None) if self.busy else None,
                "complete": self.complete,
                "progress": self.progress,
                "status": L(*self._status),
                "error": L(*self._error),
                "device_text": L(*self._device_text),
                "imu_text": L(*self._imu_text),
                "motion_text": L(*self._motion_text),
                "stream_fps": self.stream_fps,
                "firmware_version": firmware_version,
                "saved_path": str(self.saved_path) if self.saved_path else "",
                "auto_capture": self.auto_capture,
                "rms_threshold": self.rms_threshold,
                "auto_status": L(*self._auto_status),
            }

    def retranslate(self) -> None:
        """Rebuild the step list in the newly selected language."""
        with self._lock:
            self._steps = calibration_steps(self.side, getattr(self.args, "calibration_workflow", "simplified"),
                                        getattr(self.args, "include_return_open", False),
                                        getattr(self.args, "include_parallel_adduct", True))

    def reset_pose_wait(self) -> None:
        """Require a fresh presentation after a retry, navigation or reconnect."""
        self._pose_presented_step = None
        self._pose_displayed_step = None
        self._pose_presented_at = None
        self._auto_stable_since = None

    def mark_pose_presented(self) -> None:
        """Start the grace period when the GUI has displayed this pose."""
        if self._pose_displayed_step != self.current_step:
            self._pose_displayed_step = self.current_step
            self._pose_presented_step = self.current_step
            self._pose_presented_at = time.monotonic()
            self._auto_stable_since = None

    def pose_wait_remaining(self) -> float:
        if self._is_compute_step(self.step):
            return 0.0
        if (self._pose_displayed_step != self.current_step
                or self._pose_presented_step != self.current_step
                or self._pose_presented_at is None):
            return _POSE_PRESENTATION_DURATION_S
        return max(0.0, _POSE_PRESENTATION_DURATION_S
                   - (time.monotonic() - self._pose_presented_at))

    def reject_pose_presentation(self, message: str) -> None:
        _record_calibration_failure(self, "pose_presentation", message, sys.exc_info())
        with self._lock:
            self.reset_pose_wait()
            self.auto_capture = False
            self._error = (message, message)
            self._status = ("姿势引导图不可用，采集已暂停。",
                            "Pose reference unavailable; capture is paused.")

    def _start_worker(self, target, name: str, *,
                      pause_auto_on_error: bool = False, activity=None) -> bool:
        with self._lock:
            if self.busy:
                return False
            self.busy = True
            self._activity = activity
            self._error = ("", "")
            if activity is not None:
                self._status = _operation_status(activity)

        def run():
            try:
                target()
            except BaseException as exc:  # Keep background errors inside the GUI.
                message = (str(getattr(exc, "user_message", None) or exc).strip()
                           or exc.__class__.__name__)
                _record_calibration_failure(self, name, message, sys.exc_info())
                with self._lock:
                    self._error = (message, message)
                    self._status = ("操作失败。", "Operation failed.")
                    self._refresh_reported_failures()
                    self.reset_pose_wait()
                    if pause_auto_on_error:
                        self.auto_capture = False
                        self._auto_stable_since = None
            finally:
                with self._lock:
                    self.busy = False
                    self._activity = None

        self._worker = threading.Thread(target=run, name=name, daemon=True)
        try:
            self._worker.start()
        except BaseException as exc:
            _record_calibration_failure(self, name + ":start", str(exc), sys.exc_info())
            with self._lock:
                self.busy = False
                self._activity = None
            raise
        return True

    def reset_session(self, status: tuple[str, str] | None = None) -> bool:
        """Tear down a connected glove and reset the calibration session.

        Returns True when a connected backend was shut down. Does not touch
        the status text if nothing was connected. Safe to call from the GUI
        thread at any time; shutdown runs after the lock is released.
        """
        with self._lock:
            if self.busy:
                return False
            backend = self.backend
            was_connected = backend is not None or self.connected
            self.backend = None
            self.connected = False
            self.session_started = False
            self.completed_steps.clear()
            self.skipped_steps.clear()
            self._repair_queue.clear()
            self._failed_steps.clear()
            self._failure_tracking = False
            self._direct_repair = False
            self._single_step = False
            self.current_step = 0
            self.reset_pose_wait()
            self.saved_path = None
            self.locked_side = None
            self._device_text = ("未连接", "Not connected")
            self._imu_text = ("IMU 就绪：0 / 16", "IMUs ready: 0 / 16")
            self._motion_text = ("运动 RMS：--", "Motion RMS: --")
            self.stream_fps = 0.0
            if was_connected:
                self._status = status or (
                    "请连接手套以开始。", "Connect a glove to begin.")
            self._error = ("", "")
        if backend is not None:
            backend.shutdown()
        return was_connected

    def hand_over_to_dual(self) -> None:
        """Give up local control of the capture gate to the dual coordinator.

        The coordinator fires a capture only when *both* hands are ready at
        once, so a hand must stop gating itself -- otherwise it would keep
        capturing alone between the joint ticks.  The firmware side correction
        is disabled at the same time, matching the hands the coordinator used
        to connect itself: with two gloves attached a mismatched side is a
        swapped pair, and that has to be reported rather than silently fixed
        by rebooting the glove as the other hand.
        """
        with self._lock:
            self.auto_capture = False
            self.auto_correct_side = False
            self._auto_stable_since = None
            self.reset_pose_wait()

    def release_from_dual(self) -> None:
        """Take the single-hand rules back after the pair breaks up.

        Both flags describe the *next* connect and the capture gate, not the
        session in progress, so the glove keeps its already-locked firmware
        side; the window reapplies the user's auto-capture choice right after.
        """
        with self._lock:
            self.auto_correct_side = True
            self.reset_pose_wait()
            self._auto_stable_since = None

    def set_output_filename(self, filename: str) -> Path:
        with self._lock:
            if self.busy:
                raise RuntimeError(L("请等待当前操作完成。",
                                     "Wait for the current operation to finish."))
            self.output = calibration_output_with_name(self.output, filename)
            self._error = ("", "")
            return self.output

    def report_error(self, message: str) -> None:
        _record_calibration_failure(self, "stage_failure", message, sys.exc_info())
        with self._lock:
            self._error = (str(message), str(message))
            self._status = ("操作失败。", "Operation failed.")

    def _auto_bind_connected_glove(self, backend) -> None:
        """Persist the USB serial of a newly-connected glove to its hand side.

        Single-hand connect already opens a brand-new glove's COM port through
        the live detection combo, but the serial would stay out of
        ``glove_devices.json`` -- there is no Bind button any more, so the
        connect itself is the onboarding.  The side comes from the firmware
        version digit (``_boot_backend``), which is why this runs after the
        backend is up: that is what makes a fresh glove resolvable for the live
        viewer, and lets a second new glove be calibrated for dual-hand mode.
        """
        serial = str(getattr(backend, "bound_serial", "") or "").strip().upper()
        if not serial:
            return
        registry_path = Path(self.args.registry)
        try:
            registry = load_device_registry(registry_path)
        except GloveDeviceError:
            return
        if serial in registry[self.side]["usb_serials"]:
            return
        try:
            set_glove_serial(self.side, serial, registry_path)
        except GloveDeviceError:
            return

    def connect(self, serial_port: str | None = None) -> bool:
        """Boot the backend and mark the session as connected."""
        def work():
            with self._lock:
                self._status = (
                    "正在连接并等待全部 16 个 IMU…",
                    "Connecting and waiting for all 16 IMUs...")
            backend = self._boot_backend(serial_port)
            self._auto_bind_connected_glove(backend)
            with self._lock:
                self.backend = backend
                self.connected = True
                self.session_started = False
                self.completed_steps.clear()
                self.skipped_steps.clear()
                self.current_step = 0
                self.reset_pose_wait()
                port = backend.hand_config.serial_port or "automatic USB discovery"
                side_zh = "左" if self.side == "left" else "右"
                side_en = "Left" if self.side == "left" else "Right"
                self._device_text = (
                    f"{side_zh}手套 | {port}", f"{side_en} glove | {port}")
                self._status = (
                    "全部 16 个 IMU 已就绪。开始新的标定会话。",
                    "All 16 IMUs are ready. Start a new calibration session.")
                self._health_time = time.monotonic()
                self._health_count = backend.hand.buffer.get_counter()
        return self._start_worker(work, "hand2mm-calibration-connect")

    def start_new_session(self, *, enable_auto: bool = True) -> bool:
        def work():
            backend = self.backend
            if backend is None:
                raise RuntimeError(L("开始标定前请先连接手套。",
                                     "Connect a glove before starting calibration."))
            # Root reset already invalidates installation and contact data.
            # Calling the downstream reset commands after this would be
            # rejected because the root calibrator intentionally no longer
            # exists.
            backend.hand.update_root_calibrator(MoCapCalibrateRootType.RESET)
            with self._lock:
                self.session_started = True
                self.completed_steps.clear()
                self.skipped_steps.clear()
                self.current_step = 0
                self.reset_pose_wait()
                self.saved_path = None
                self._single_step = False
                self._repair_queue.clear()
                self._failed_steps.clear()
                self._direct_repair = False
                self._failure_tracking = False
                self.auto_capture = enable_auto
                self._auto_stable_since = None
                self._auto_last_step = -1
                self._status = (
                    "新标定会话已开始。请采集水平姿势。",
                    "New calibration session started. Capture the level pose.")
        return self._start_worker(work, "hand2mm-calibration-reset")

    def _execute_step(self, step_index: int, *, capture_only: bool = False, solve_only: bool = False) -> None:
        """Execute one step synchronously.

        Single-hand mode wraps this method in its normal worker.  The dual
        coordinator keeps per-hand state in this process while contact fitting
        can run in dedicated processes from detached capture snapshots.
        """
        step_index = int(step_index)
        step = self._steps[step_index]
        with self._lock:
            if not solve_only:
                from common.calibration_workflow import step_id, invalidated_step_ids
                invalid = invalidated_step_ids(step_id(step.flow, step.trigger),
                    workflow=getattr(self.args, "calibration_workflow", "simplified"))
                self.completed_steps = {i for i in self.completed_steps
                                        if step_id(self._steps[i].flow, self._steps[i].trigger) not in invalid}
                self.skipped_steps.intersection_update(self.completed_steps)
                self.saved_path = None
        backend = self.backend
        if backend is None or not self.connected:
            raise RuntimeError(L("采集标定数据前请先连接手套。",
                                 "Connect a glove before capturing calibration data."))
        if not self.session_started:
            raise RuntimeError(L("请先开始新的标定会话。",
                                 "Start a new calibration session first."))
        computing = solve_only or self._is_compute_step(step)
        from common.calibration_workflow import step_id
        step_identifier = step_id(step.flow, step.trigger)
        serial_compute = computing and step_identifier != "contact_compute"
        if not computing and backend.hand.missing_imu_ids:
            raise RuntimeError(L(
                "标定继续前必须全部 16 个 IMU 就绪。",
                "All 16 IMUs must be ready before calibration can continue."))
        with self._lock:
            self._activity = "compute" if computing else "capture"
            self._status = _operation_status(self._activity)
        before_revision = backend.hand.mano_state.calibration_result_revision
        callback = getattr(backend.hand, {"root": "update_root_calibrator",
                    "installation": "update_installation_calibrator",
                    "fist": "update_fist_calibrator",
                    "adduct": "update_parallel_adduct"}.get(step.flow, "update_shape_calibrator"))
        trigger = MoCapCalibrateFistType.CALC if solve_only else step.trigger
        with self._compute_lock if computing else nullcontext():
            with _CALIBRATION_COMPUTE_LOCK if serial_compute else nullcontext():
                callback(trigger)
        state = backend.hand.mano_state
        if state.calibration_result_revision <= before_revision:
            raise RuntimeError(L("标定命令未完成。",
                                 "The calibration command did not complete."))
        if not state.last_calibration_ok:
            raise RuntimeError(state.last_calibration_message)
        result_message = state.last_calibration_message
        if step.flow == "fist" and step.trigger == MoCapCalibrateFistType.CAPTURE and not solve_only:
            if capture_only:
                return
            if self._repair_queue or self._direct_repair:
                self._repair_fist_completed = True
            else:
                try:
                    self._execute_step(step_index, solve_only=True)
                except Exception:
                    self.auto_capture = False
                    self._auto_stable_since = None
                    raise
                return
        recompute = False
        with self._lock:
            from common.calibration_workflow import step_id
            # Automatic retries are real repairs too. Do not leave a stale
            # failure blocking complete after this same capture/solve passed.
            self._failed_steps.discard(step_id(step.flow, step.trigger))
            self._failure_tracking = bool(self._failed_steps)
            self.completed_steps.add(step_index)
            # 计算步骤与最后平展验证把结果摘要追加到状态里，
            # 让用户能看到例如"握拳偏移 index twist +3.1° spread -2.0°"或
            # "精细接触标定残差 1.2mm"这类量化结果。
            detail = ""
            if (self._is_compute_step(step)
                    or step.flow == "fist"
                    or step.trigger == MoCapCalibrateShapeType.VERIFY_OPEN) and result_message:
                detail = "\n" + result_message
            if self._repair_queue:
                from common.calibration_workflow import step_id
                captured_id = step_id(step.flow, step.trigger)
                self._failed_steps.discard(captured_id)
                if captured_id == self._repair_queue[0]:
                    self._repair_queue.pop(0)
                if self._repair_queue:
                    self.current_step = self._index_for_step_id(self._repair_queue[0])
                    self.reset_pose_wait()
                else:
                    self.auto_capture = False
                    recompute = captured_id != "verify_open"
                    if not self._failed_steps:
                        self._failure_tracking = False
            elif self._single_step:
                self.auto_capture = False
                self._single_step = False
                self.current_step = step_index
                if self._direct_repair:
                    from common.calibration_workflow import step_id
                    self._failed_steps.discard(step_id(step.flow, step.trigger))
                    self._direct_repair = False
                    if not self._failed_steps:
                        self._failure_tracking = False
                        recompute = step.trigger != MoCapCalibrateShapeType.VERIFY_OPEN
                self._status = ("本步骤已完成。", "Step completed.")
            elif step_index + 1 < len(self._steps):
                self.current_step = step_index + 1
                self.reset_pose_wait()
                self._status = (
                    "本步骤已完成。请继续下一步。" + detail,
                    "Step completed. Continue to the next step." + detail)
            else:
                self._status = (
                    "IMU 标定已完成。请保存标定文件。" + detail,
                    "IMU calibration completed. Save the calibration file." + detail)
        if recompute:
            self._recompute_existing()

    def capture_current_step(self) -> bool:
        step_index = self.current_step
        if self.pose_wait_remaining() > 0.0:
            return False
        return self._start_worker(
            lambda: self._execute_step(step_index),
            f"hand2mm-calibration-step-{step_index}",
            pause_auto_on_error=self._is_compute_step(self._steps[step_index]),
            activity="compute" if self._is_compute_step(self._steps[step_index]) else "capture")

    def _can_skip_current_step(self, *, allow_busy: bool = False) -> bool:
        index = self.current_step
        return ((allow_busy or not self.busy) and self.connected and self.session_started
                and self.backend is not None and index == len(self._steps) - 1
                and self._steps[index].trigger == MoCapCalibrateShapeType.VERIFY_OPEN
                and index not in self.completed_steps
                and all(i in self.completed_steps for i in range(index)))

    def _skip_current_step(self, *, allow_busy: bool = False) -> None:
        if not self._can_skip_current_step(allow_busy=allow_busy):
            raise RuntimeError("Return-open verification cannot be skipped at this step")
        index = self.current_step
        state = self.backend.hand.mano_state
        before = state.calibration_result_revision
        self.backend.hand.skip_return_open_validation()
        if state.calibration_result_revision <= before or not state.last_calibration_ok:
            raise RuntimeError(state.last_calibration_message or "Skip did not complete")
        with self._lock:
            self.completed_steps.add(index)
            self.skipped_steps.add(index)
            self._failed_steps.discard('verify_open')
            self._failure_tracking = bool(self._failed_steps)
            self._repair_queue = [value for value in self._repair_queue if value != 'verify_open']
            self.saved_path = None
            self._status = ("平展验证已跳过，标定未经验证。", "Open verification skipped; calibration is unverified.")

    def skip_current_step(self) -> bool:
        if not self._can_skip_current_step():
            return False
        return self._start_worker(
            lambda: self._skip_current_step(allow_busy=True),
            "hand2mm-calibration-skip")

    def go_to_step(self, index: int) -> None:
        with self._lock:
            if self.busy or not self.session_started:
                return
            target = max(0, min(int(index), len(self._steps) - 1))
            from common.calibration_workflow import step_id
            self._refresh_reported_failures()
            target_id = step_id(self._steps[target].flow, self._steps[target].trigger)
            self._direct_repair = target_id in self._failed_steps
            if self._direct_repair:
                self._repair_fist_completed = any(self._steps[i].flow == "fist" for i in self.completed_steps)
            self._single_step = True
            self._repair_queue.clear()
            self.auto_capture = True
            self.current_step = target
            self.reset_pose_wait()
            self._error = ("", "")
            self._status = (
                "请查看姿势说明，然后执行此步骤。",
                "Review the pose instruction, then run this step.")

    def _index_for_step_id(self, value: str) -> int:
        from common.calibration_workflow import step_id
        return next(i for i, step in enumerate(self._steps)
                    if step_id(step.flow, step.trigger) == value)

    def _reported_repair_ids(self):
        if self.backend is None:
            return ()
        from common.calibration_workflow import step_id
        reported = list(getattr(self.backend.hand.mano_state, 'last_calibration_retry_steps', ()) or ())
        active = {step_id(step.flow, step.trigger) for step in self._steps}
        if (getattr(self.args, 'calibration_workflow', 'simplified') == 'simplified'
                and any(value in reported for value in ('installation_open', 'installation_compute'))):
            reported = ['root_level', 'root_up', 'root_compute', *reported]
        gestures = [value for value in reported if value in active and value != 'contact_compute']
        if any(value != 'verify_open' for value in gestures):
            gestures = [value for value in gestures if value != 'verify_open']
        return tuple(dict.fromkeys(gestures))

    def _refresh_reported_failures(self):
        reported = self._reported_repair_ids()
        if not reported:
            return
        state = self.backend.hand.mano_state
        revision = getattr(state, 'calibration_result_revision', None)
        if revision == getattr(self, '_failure_revision', None) and self._failure_tracking:
            return
        primary = any(value.startswith(('root_', 'installation_')) for value in reported)
        if primary:
            self._failed_steps = set(reported)
            self.auto_capture = False
            self._auto_stable_since = None
            self._repair_queue.clear()
            from common.calibration_workflow import step_id, invalidated_step_ids
            invalid = set().union(*(invalidated_step_ids(value,
                getattr(self.args, 'calibration_workflow', 'simplified')) for value in reported))
            self.completed_steps = {i for i in self.completed_steps
                                   if step_id(self._steps[i].flow, self._steps[i].trigger) not in invalid}
            self.skipped_steps.intersection_update(self.completed_steps)
        else:
            self._failed_steps.update(reported)
        self._failure_revision = revision
        self._failure_tracking = bool(self._failed_steps)

    def _recompute_existing(self) -> None:
        with self._lock:
            self._activity = "compute"
            self._status = _operation_status("compute")
        hand = self.backend.hand
        state = hand.mano_state
        before = state.calibration_result_revision
        for value in ("contact_compute", "verify_open"):
            try:
                self.completed_steps.discard(self._index_for_step_id(value))
            except StopIteration:
                pass
        self.skipped_steps.intersection_update(self.completed_steps)
        self.saved_path = None
        with self._compute_lock, _CALIBRATION_COMPUTE_LOCK:
            hand.recompute_calibration()
        if state.calibration_result_revision <= before or not state.last_calibration_ok:
            self._refresh_reported_failures()
            raise RuntimeError(state.last_calibration_message or "Recompute failed")
        self._failed_steps.clear()
        self._failure_tracking = False
        for value in ("contact_compute", "fist_capture"):
            if value == "fist_capture" and not self._repair_fist_completed:
                continue
            try:
                self.completed_steps.add(self._index_for_step_id(value))
            except StopIteration:
                pass
        self._error = ("", "")
        self._status = ("已有采样重新计算完成。", "Existing captures recomputed.")

    def recompute_existing(self) -> bool:
        if not self.connected or not self.session_started:
            return False
        self._repair_fist_completed = any(self._steps[i].flow == "fist" for i in self.completed_steps)
        self.saved_path = None
        return self._start_worker(self._recompute_existing, "calibration-recompute",
                                  pause_auto_on_error=True, activity="compute")

    def repair_failed_steps(self) -> bool:
        if self.busy or not self.connected or not self.session_started:
            return False
        state = self.backend.hand.mano_state
        self._refresh_reported_failures()
        reported = list(self._reported_repair_ids())
        ids = [step_id for step_id in reported if step_id in self._failed_steps]
        ids.extend(value for value in sorted(self._failed_steps) if value not in ids)
        try:
            indices = [self._index_for_step_id(value) for value in ids]
        except StopIteration:
            self.report_error("Unknown calibration repair step")
            return False
        if not indices:
            self.report_error("No failed gestures are available for repair")
            return False
        self._repair_fist_completed = any(self._steps[i].flow == "fist" for i in self.completed_steps)
        self._repair_queue = ids
        self.current_step = indices[0]
        self._single_step = False
        self.auto_capture = True
        self.saved_path = None
        self._error = ("", "")
        self.reset_pose_wait()
        return True

    def save(self) -> bool:
        def work():
            backend = self.backend
            if backend is None or not self.complete:
                raise RuntimeError(L("保存前请完成所有标定步骤。",
                                     "Complete every calibration step before saving."))
            payload = backend.build_payload()
            payload["tool"] = "imu_calibration_gui"
            path = write_calibration_output(
                self.output, payload, force=self.replace_output)
            backend.hand.commit_parallel_adduct()
            with self._lock:
                self.saved_path = path
                self._status = (
                    f"标定保存成功：{path}", f"Calibration saved successfully: {path}")
        return self._start_worker(work, "hand2mm-calibration-save")

    def refresh_health(self) -> None:
        if getattr(self, '_activity', None) == 'compute' or self._is_compute_step(self.step):
            return
        backend = self.backend
        if backend is None or not self.connected:
            return
        now = time.monotonic()
        if now - self._health_time < 0.5:
            return
        counter = backend.hand.buffer.get_counter()
        fps = (counter - self._health_count) / max(now - self._health_time, 1e-9)
        self._health_time = now
        self._health_count = counter
        missing = backend.hand.missing_imu_ids
        simple_level = (getattr(self.args, "calibration_workflow", "simplified") == "simplified"
                        and self.step.trigger == MoCapCalibrateRootType.HORIZONTAL)
        imu_ids = (0,) if self.step.flow == "root" and not simple_level else None
        total_rms, worst_rms = compute_motion_rms(backend.hand.buffer, MOTION_WINDOW_FRAMES, imu_ids=imu_ids)
        with self._lock:
            self.stream_fps = fps
            self._total_rms = total_rms
            self._worst_rms = worst_rms
            ready = 16 - len(missing)
            if missing:
                self._imu_text = (
                    f"IMU 就绪：{ready} / 16 | 缺失：{', '.join(missing)}",
                    f"IMUs ready: {ready} / 16 | Missing: {', '.join(missing)}")
            else:
                self._imu_text = (
                    f"IMU 就绪：{ready} / 16", f"IMUs ready: {ready} / 16")
            self._motion_text = (
                f"运动 RMS：平均 {total_rms:.1f}° | 最差 {worst_rms:.1f}°",
                f"Motion RMS: {total_rms:.1f} deg average | "
                f"{worst_rms:.1f} deg worst IMU")

    def _is_compute_step(self, step: CalibrationStep) -> bool:
        return step.trigger in (
            MoCapCalibrateRootType.CALC,
            MoCapCalibrateInstallationType.CALC,
            MoCapCalibrateShapeType.CALC,
            MoCapCalibrateFistType.CALC,
        )

    def _angle_ready(self, step: CalibrationStep) -> bool:
        """True when the live angle meets this step's pose requirement.

        Installation/shape steps have no angle target (stillness alone gates
        them).  For root steps the live angle is measured relative to the
        captured Level pose; on the very first (Level) capture there is no
        reference yet, so stillness alone gates it there too.
        """
        if step.flow != "root":
            return True
        snap = self.root_angle_snapshot()
        if snap is None:
            return False
        if not snap["base_ready"]:
            # First Level capture: the 0-degree reference is being captured
            # right now, so there is no live angle to compare against.
            return step.trigger == MoCapCalibrateRootType.HORIZONTAL
        live = snap["live_angle_deg"]
        if live is None:
            return False
        target = snap["target_deg"]
        if target == 0.0:
            return live < ROOT_LEVEL_ANGLE_TOLERANCE_DEG
        if abs(live - target) > _ROOT_ANGLE_GOOD_BAND_DEG:
            return False
        restart_report = snap.get("restart_report")
        if restart_report is not None and restart_report["restart_required"]:
            return False
        axis_report = snap.get("axis_report")
        if axis_report is not None and float(axis_report["max_deg"]) > ROOT_AXIS_RESIDUAL_LIMIT_DEG:
            return False
        if not snap.get("confirmed_wrist"):
            # Only the first Up may establish the second reference direction.
            # Navigation must not turn missing prerequisites into a scalar-only
            # acceptance route for Down, Roll or Yaw.
            return (step.trigger == MoCapCalibrateRootType.VERTICAL_UP
                    and 0 in self.completed_steps)
        if snap.get("confirmed_wrist"):
            # The confirmed reference cannot rotate to fit the active pose.
            # A 90-degree turn about the wrong axis must not advance the guide.
            orientation = self._root_orientation_from_snapshot(snap, step)
            correction = orientation.get("correction_deg")
            if not orientation["reference_ready"] or correction is None:
                return False
            if np.linalg.norm(correction) > _ROOT_ANGLE_GOOD_BAND_DEG + 1e-9:
                return False
        return True

    def _rms_ready(self) -> bool:
        simple_level = (getattr(self.args, "calibration_workflow", "simplified") == "simplified"
                        and self.step.trigger == MoCapCalibrateRootType.HORIZONTAL)
        if simple_level:
            return (self.backend is not None and not self.backend.hand.missing_imu_ids
                    and self._worst_rms < self.rms_threshold)
        return self._total_rms < self.rms_threshold

    def auto_capture_readiness(self) -> tuple[bool, bool, bool]:
        """Return ``(warm, rms_ok, angle_ok)`` for the current step.

        A read-only readiness probe used both by this controller's own
        auto-capture and by the bimanual coordinator's joint gate.  ``warm``
        guards the buffer warm-up window (``compute_motion_rms`` reports 0.0
        before enough frames arrive, which would look like perfect stillness).
        """
        if getattr(self, '_activity', None) == 'compute' or self._is_compute_step(self.step):
            return True, True, True
        if self.pose_wait_remaining() > 0.0:
            return False, False, False
        backend = self.backend
        warm = (backend is not None
                and backend.hand.buffer.get_counter() >= _AUTO_MIN_FRAMES)
        return (
            warm,
            self._rms_ready(),
            self._angle_ready(self.step),
        )

    def auto_capture_tick(self) -> None:
        """Drive the hands-free capture flow; called from the GUI tick.

        Compute steps fire on arrival. A failed compute switches auto-capture
        off until explicit retry. Failed captures repeat after stability. Capture steps
        fire once the motion RMS stays below ``rms_threshold`` and, for root
        poses, the live angle stays in the good band for the stable duration.
        """
        if not self.auto_capture:
            self._auto_stable_since = None
            return
        # Connected/session first, busy second: the connecting worker sets
        # ``connected`` only when it is done, so checking ``busy`` first would
        # report "capturing..." for the whole connect instead of leaving the
        # connect's own status on screen.
        if not self.connected or not self.session_started:
            self._auto_stable_since = None
            return
        if self.complete and not self._single_step and not self._repair_queue:
            self.auto_capture = False
            self._auto_stable_since = None
            self._auto_status = ("标定已完成，请保存。", "Calibration complete; save the result.")
            return
        if self.busy:
            self._auto_stable_since = None
            self._auto_status = _operation_status(getattr(self, "_activity", None))
            return
        if self.current_step != self._auto_last_step:
            self._auto_stable_since = None
            self._auto_last_step = self.current_step
        step = self.step

        if (self.current_step == len(self._steps) - 1
                and self.current_step in self.completed_steps
                and not self._single_step and not self._repair_queue):
            self.auto_capture = False
            self._auto_status = ("当前步骤已完成，请修复其它提示的步骤。",
                                 "This step is complete; repair the other reported steps.")
            return

        if self._is_compute_step(step):
            now = time.monotonic()
            if (self._auto_stable_since is None
                    or now - self._auto_stable_since >= _AUTO_COMPUTE_RETRY_S):
                self._auto_stable_since = now
                self.capture_current_step()
                self._auto_status = (
                    "自动采集：正在执行计算步骤…",
                    "Auto-capture: running the compute step...")
            else:
                self._auto_status = (
                    "自动采集：等待计算步骤完成…",
                    "Auto-capture: waiting for the compute step to finish...")
            return

        remaining = self.pose_wait_remaining()
        if remaining > 0.0:
            self._auto_stable_since = None
            self._auto_status = (
                f"请先看清并摆好姿势：{remaining:.1f} 秒后开始检测…",
                f"Review and match the pose: detection starts in {remaining:.1f}s...")
            return

        backend = self.backend
        if backend is not None and backend.hand.buffer.get_counter() < _AUTO_MIN_FRAMES:
            self._auto_stable_since = None
            self._auto_status = (
                "自动采集：等待 IMU 数据…",
                "Auto-capture: waiting for IMU data...")
            return

        rms_ok = self._rms_ready()
        angle_ok = self._angle_ready(step)
        if rms_ok and angle_ok:
            now = time.monotonic()
            if self._auto_stable_since is None:
                self._auto_stable_since = now
            if now - self._auto_stable_since >= _AUTO_STABLE_DURATION_S:
                self._auto_stable_since = None
                self.capture_current_step()
                return
            self._auto_status = (
                "自动采集：保持当前姿势…",
                "Auto-capture: hold the current pose...")
        else:
            self._auto_stable_since = None
            if not rms_ok:
                self._auto_status = (
                    f"自动采集：等待手部稳定（RMS 最差 {self._worst_rms:.1f}°"
                    f" ≥ {self.rms_threshold:.1f}°）…",
                    f"Auto-capture: waiting for the hand to settle "
                    f"(worst RMS {self._worst_rms:.1f} deg >= "
                    f"{self.rms_threshold:.1f} deg)...")
            else:
                self._auto_status = (
                    "自动采集：请按虚实模型和 XYZ 箭头调整朝向…",
                    "Auto-capture: match the ghost hand using the XYZ arrows...")

    def _guidance_generation(self):
        with self._lock:
            state = getattr(getattr(self.backend, "hand", None), "mano_state", None)
            return (id(self.backend), self.side, self.current_step,
                    self.session_started, frozenset(self.completed_steps),
                    getattr(state, "calibration_result_revision", 0))

    def begin_guidance_tick(self) -> None:
        self._guidance_tick_active = True
        self._guidance_tick_blocked = False
        self._guidance_tick = None
        self.root_angle_snapshot()

    def end_guidance_tick(self) -> None:
        self._guidance_tick = None
        self._guidance_tick_active = False
        self._guidance_tick_blocked = False

    def root_angle_snapshot(self) -> dict | None:
        if not getattr(self, "_guidance_tick_active", False):
            return self._read_root_angle_snapshot()
        if self._guidance_tick_blocked:
            return None
        generation = self._guidance_generation()
        pinned = self._guidance_tick
        if pinned is not None and pinned[0] == generation:
            return pinned[1]
        snapshot = self._read_root_angle_snapshot()
        if generation != self._guidance_generation():
            # If sampling straddles generations, every remaining consumer in
            # this tick sees unavailable input. The next tick starts afresh.
            self._guidance_tick = None
            self._guidance_tick_blocked = True
            return None
        self._guidance_tick = (generation, snapshot)
        return snapshot

    def _read_root_angle_snapshot(self) -> dict | None:
        """Live rotation data for the guided root steps.

        The angle shown is the same relative-rotation quantity the root solver
        measures, but the current orientation is a short rolling mean (the
        same 30-frame method used for a capture):
        ``|R_current_mean * R_base^-1|``.  This prevents a transition frame
        from being displayed as though it were the held calibration pose.

        Returns None when the readout should be hidden (no connected root
        step).  Safe to call from the GUI thread; the backend only swaps
        whole rotation references during captures.
        """
        backend = self.backend
        if backend is None or not self.connected or not self.session_started:
            return None
        step = self.step
        if step.flow != "root" or self._is_compute_step(step):
            return None
        state = backend.hand.mano_state
        base_ready = bool(state.calib_root_pose_ready.get("horizontal"))
        base = state.calib_root_horizontal_pose if base_ready else None

        live_angle = None
        live_motion_rms = None
        live_sample_count = 0
        current_pose = None
        if base is not None:
            buffer = backend.hand.buffer
            counter = buffer.get_counter()
            now = time.monotonic()
            if counter != self._live_root_counter:
                self._live_root_counter = counter
                self._live_root_updated_at = now
            recent_rotations = []
            sample_count = (min(counter, _LIVE_ROOT_ANGLE_WINDOW_FRAMES)
                            if now - self._live_root_updated_at <= 0.6
                            and not {0, "imu_0"}.intersection(
                                backend.hand.missing_imu_ids) else 0)
            if sample_count:
                latest, _, latest_error = buffer.peek(counter - 1)
                if (latest_error is not None or latest is None
                        or not bool(latest.valid_mask[0])):
                    sample_count = 0
            for offset in range(sample_count):
                frame, _, err = buffer.peek(counter - 1 - offset)
                if (err is None and frame is not None
                        and bool(frame.valid_mask[0])):
                    recent_rotations.append(frame.imu_rotation)
            if recent_rotations:
                # Match the averaging used by get_averaged_hand_pose_input()
                # for the actual root-pose capture.  The RMS is surfaced to
                # distinguish a held pose from a turn still in progress.
                current = get_average_rotation(recent_rotations)
                current_pose = current
                live_angle = float(np.degrees(
                    (current[0] * base[0].inv()).magnitude()))
                wrist_deviation_deg = np.asarray([
                    np.degrees((rotation[0] * current[0].inv()).magnitude())
                    for rotation in recent_rotations
                ])
                live_motion_rms = float(np.sqrt(np.mean(wrist_deviation_deg ** 2)))
                live_sample_count = len(recent_rotations)

        captured = {}
        for _trigger, name, _label in _ROOT_POSE_READOUT:
            stored = (
                getattr(state, f"calib_root_{name}_pose", None)
                if state.calib_root_pose_ready.get(name) else None)
            captured[name] = (
                None if stored is None or base is None
                else float(np.degrees((stored[0] * base[0].inv()).magnitude())))

        axis_poses = {
            "z_rot_pose_1": (
                state.calib_root_vertical_up_pose
                if state.calib_root_pose_ready.get("vertical_up") else None),
            "z_rot_pose_2": (
                state.calib_root_vertical_down_pose
                if state.calib_root_pose_ready.get("vertical_down") else None),
            "roll_pose": (
                state.calib_root_roll_pose
                if state.calib_root_pose_ready.get("roll") else None),
            "yaw_pose": (
                state.calib_root_yaw_pose
                if state.calib_root_pose_ready.get("yaw") else None),
        }
        # Keep confirmed captures separate from the active sample. Fitting the
        # reference to the pose being guided would hide its directional error.
        confirmed_wrist = {}
        for index, pose_step in enumerate(self._steps):
            if index not in self.completed_steps or pose_step.flow != "root":
                continue
            for trigger, name, _label in _ROOT_POSE_READOUT:
                if pose_step.trigger == trigger and state.calib_root_pose_ready.get(name):
                    confirmed_wrist[name] = getattr(state, f"calib_root_{name}_pose")[0]
        for key, name in (("z_rot_pose_1", "vertical_up"),
                          ("z_rot_pose_2", "vertical_down"),
                          ("roll_pose", "roll"), ("yaw_pose", "yaw")):
            if name not in confirmed_wrist:
                axis_poses[key] = None
        for name in captured:
            if name not in confirmed_wrist:
                captured[name] = None
        current_pose_name = {
            MoCapCalibrateRootType.VERTICAL_UP: "z_rot_pose_1",
            MoCapCalibrateRootType.VERTICAL_DOWN: "z_rot_pose_2",
            MoCapCalibrateRootType.ROLL: "roll_pose",
            MoCapCalibrateRootType.YAW: "yaw_pose",
        }.get(step.trigger)
        if current_pose_name is not None and current_pose is not None:
            axis_poses[current_pose_name] = current_pose
        axis_report = (
            root_axis_residuals(base, axis_poses, self.side)
            if base is not None else None)
        restart_report = vertical_pair_impossibility(
            base, axis_poses["z_rot_pose_1"], axis_poses["z_rot_pose_2"])

        snapshot = {
            "base_ready": base_ready,
            "live_angle_deg": live_angle,
            "live_motion_rms_deg": live_motion_rms,
            "live_sample_count": live_sample_count,
            "axis_report": axis_report,
            "restart_report": restart_report,
            "target_deg": (
                0.0 if step.trigger == MoCapCalibrateRootType.HORIZONTAL
                else _ROOT_ANGLE_TARGET_DEG),
            "is_calc": step.trigger == MoCapCalibrateRootType.CALC,
            "captured": captured,
            "base_wrist": base[0] if base is not None else None,
            "live_wrist": current_pose[0] if current_pose is not None else None,
            "confirmed_wrist": confirmed_wrist,
            "direction_required": step.trigger in (
                MoCapCalibrateRootType.VERTICAL_DOWN, MoCapCalibrateRootType.ROLL,
                MoCapCalibrateRootType.YAW),
        }
        if not self._is_compute_step(step):
            snapshot["orientation_state"] = self._root_orientation_from_snapshot(snapshot, step)
            snapshot["orientation_trigger"] = step.trigger
        return snapshot

    def root_orientation_snapshot(self, step_index: int | None = None) -> dict | None:
        step = self._steps[self.current_step if step_index is None else step_index]
        if step.flow != "root" or self._is_compute_step(step):
            return None
        snapshot = self.root_angle_snapshot()
        if snapshot is None:
            return None
        return self._root_orientation_from_snapshot(snapshot, step)

    def _root_orientation_from_snapshot(self, snapshot: dict, step: CalibrationStep) -> dict:
        if snapshot.get("orientation_trigger") == step.trigger:
            return snapshot["orientation_state"]
        names = {MoCapCalibrateRootType.HORIZONTAL: "horizontal",
                 MoCapCalibrateRootType.VERTICAL_UP: "vertical_up",
                 MoCapCalibrateRootType.VERTICAL_DOWN: "vertical_down",
                 MoCapCalibrateRootType.ROLL: "roll",
                 MoCapCalibrateRootType.YAW: "yaw",
                 MoCapCalibrateRootType.CALC: "calc"}
        result = build_orientation_state(
            self.side, names[step.trigger], snapshot.get("base_wrist"),
            snapshot.get("live_wrist"), snapshot.get("confirmed_wrist", {}))
        if (step.trigger in (MoCapCalibrateRootType.VERTICAL_DOWN,
                             MoCapCalibrateRootType.ROLL, MoCapCalibrateRootType.YAW)
                and not snapshot.get("confirmed_wrist")):
            result["message"] = L("请先完成水平和指尖朝上，建立参考轴。",
                                  "Capture Level and Fingertips Up first to establish reference axes.")
        return result

    def shutdown(self) -> None:
        backend = self.backend
        if backend is not None:
            backend.shutdown()
        worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=2.0)


def _side_args(args, side: str):
    """Clone the CLI namespace for one side of a bimanual calibration.

    ``side`` drives config selection and payload side tagging through the same
    code path a single-hand controller uses.  ``out`` is cleared so the dual
    coordinator owns the (paired) output naming instead of a per-side ``--out``.
    """
    clone = argparse.Namespace(**vars(args))
    clone.side = side
    clone.out = None
    return clone


class BimanualCalibrationController:
    """Coordinate a matched left+right pair through the same calibration flow.

    Two independent ``CalibrationController`` instances each own one glove's
    backend (two ``ImuCalibrationCLI`` objects run safely side by side on two
    COM ports).  This coordinator keeps their step indices in lockstep and only
    fires a capture once *both* hands satisfy the motion-RMS and pose-angle
    requirements at the same time.
    """

    def __init__(self, args):
        self.args = args
        self.hands: dict[str, CalibrationController] = {
            side: CalibrationController(_side_args(args, side))
            for side in ("left", "right")
        }
        for hand in self.hands.values():
            hand.auto_capture = False  # the coordinator drives capture itself
            hand.auto_correct_side = False  # 位置插错应报错，而非自动纠正
        self.mode = "dual"
        self.side = "dual"
        self._steps = self.hands["left"]._steps
        self.auto_capture = True
        self.rms_threshold = DEFAULT_STABLE_RMS_DEG
        self.replace_output = bool(args.force)
        self._output_dir = getattr(args, "output_dir", None) or (
            PROJECT_ROOT / "calibration")
        self._pair_base = self._default_pair_base()
        self.saved_paths: dict[str, Path] = {}
        self._auto_stable_since: float | None = None
        self._auto_last_compute_attempt_s: float | None = None
        self._auto_last_step = -1
        self._auto_status = ("", "")
        self._status = (
            "请连接成对的左右手，然后开始双手标定。",
            "Connect a left+right pair, then start dual-hand calibration.")
        self._error = ("", "")
        self._lock = threading.RLock()
        self._busy = False
        self._activity = None
        self._worker: threading.Thread | None = None
        self._capture_step_index: int | None = None
        self._repair_sides: list[str] = []
        self._contact_pending_sides: set[str] | None = None
        self._single_step = False

    # -- helpers ------------------------------------------------------------
    def mark_pose_presented(self) -> None:
        if self._repair_sides:
            self.hands[self._repair_sides[0]].mark_pose_presented()
            return
        index = min(hand.current_step for hand in self.hands.values())
        for hand in self.hands.values():
            if hand.current_step == index:
                hand.mark_pose_presented()

    def pose_wait_remaining(self) -> float:
        if self._repair_sides:
            return self.hands[self._repair_sides[0]].pose_wait_remaining()
        index = min(hand.current_step for hand in self.hands.values())
        pending = self._pending_hands(index)
        return max((hand.pose_wait_remaining() for hand in pending.values()), default=0.0)

    def _pending_hands(self, index: int) -> dict:
        if getattr(self, "_contact_pending_sides", None) is not None:
            return {side: hand for side, hand in self.hands.items()
                    if side in self._contact_pending_sides}
        if self._single_step:
            failed = {side: hand for side, hand in self.hands.items() if hand._direct_repair}
            return failed or dict(self.hands)
        return {side: hand for side, hand in self.hands.items() if index not in hand.completed_steps}

    def reject_pose_presentation(self, message: str) -> None:
        self.auto_capture = False
        self._auto_stable_since = None
        self.report_error(message)
        for hand in self.hands.values():
            hand.reject_pose_presentation(message)

    def _start_worker(self, target, name: str, *,
                      pause_auto_on_error: bool = False, activity=None) -> bool:
        with self._lock:
            if self._busy:
                return False
            self._busy = True
            self._activity = activity
            self._error = ("", "")
            if activity is not None:
                self._status = _operation_status(activity)

        def run():
            try:
                target()
            except BaseException as exc:  # Keep background errors inside the GUI.
                message = (str(getattr(exc, "user_message", None) or exc).strip()
                           or exc.__class__.__name__)
                _record_calibration_failure(self, name, message, sys.exc_info())
                with self._lock:
                    self._error = (message, message)
                    self._status = ("操作失败。", "Operation failed.")
                    for hand in self.hands.values():
                        hand.reset_pose_wait()
                    if pause_auto_on_error:
                        self.auto_capture = False
                        self._auto_stable_since = None
                        self._auto_last_compute_attempt_s = None
            finally:
                with self._lock:
                    self._busy = False
                    self._activity = None
                    for hand in self.hands.values():
                        if not hand.busy:
                            hand._activity = None

        self._worker = threading.Thread(target=run, name=name, daemon=True)
        try:
            self._worker.start()
        except BaseException as exc:
            _record_calibration_failure(self, name + ":start", str(exc), sys.exc_info())
            with self._lock:
                self._busy = False
                self._activity = None
            raise
        return True

    def _default_pair_base(self) -> str:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"imu_calibration_pair_{timestamp}"

    def _output_paths(self) -> dict[str, Path]:
        return {
            side: self._output_dir / f"{self._pair_base}_{side}.json"
            for side in ("left", "right")
        }

    def _output_text(self) -> str:
        return "\n".join(
            str(path.resolve()) for path in self._output_paths().values())

    def _hand_readiness(self, side: str) -> dict:
        hand = self.hands[side]
        warm, rms_ok, angle_ok = hand.auto_capture_readiness()
        return {
            "connected": hand.connected,
            "warm": warm,
            "rms_ok": rms_ok,
            "angle_ok": angle_ok,
            "rms": hand._total_rms,
            "worst_rms": hand._worst_rms,
        }

    def set_output_filename(self, filename: str) -> None:
        name = str(filename).strip()
        if name.lower().endswith(".json"):
            name = name[:-5]
        if not name or name in {".", ".."}:
            raise ValueError(L("JSON 文件名无效。", "JSON file name is invalid."))
        self._pair_base = name
        self._error = ("", "")

    def report_error(self, message: str) -> None:
        _record_calibration_failure(self, "stage_failure", message, sys.exc_info())
        with self._lock:
            self._error = (str(message), str(message))
            self._status = ("操作失败。", "Operation failed.")

    # -- lifecycle ------------------------------------------------------------
    def adopt(self, hands: dict[str, CalibrationController]) -> None:
        """Take over two already-connected single-hand controllers in place.

        The pair is made of gloves the window has already opened, so this must
        not open either COM port again: a second backend on a port that is
        still open fails outright on Windows.  An earlier version connected the
        pair itself from the registry; it could therefore only ever run before
        the gloves were connected, which is exactly the limitation this
        replaces.  The two placeholders from ``__init__`` are shut down (they
        never connected, so this is bookkeeping) and each adopted hand hands
        its capture gate over to the coordinator.
        """
        for placeholder in self.hands.values():
            placeholder.shutdown()
        for hand in hands.values():
            hand.hand_over_to_dual()
        with self._lock:
            self.hands = dict(hands)
            self._steps = self.hands["left"]._steps
            self._status = (
                "已接管两只已连接的手套，可以进行双手标定。",
                "Both connected gloves taken over; dual-hand calibration is "
                "ready.")

    def detach(self) -> dict[str, CalibrationController]:
        """Hand both controllers back to the window, leaving them connected.

        The caller must drop its reference to this coordinator before the next
        tick: the rest of this class indexes ``self.hands["left"]`` and
        ``["right"]`` directly, so an empty mapping would turn those lookups
        into a ``KeyError``.
        """
        hands = dict(self.hands)
        self.hands = {}
        self.saved_paths = {}
        self._capture_step_index = None
        self._repair_sides.clear()
        self._contact_pending_sides = None
        self._single_step = False
        self._auto_stable_since = None
        self._auto_last_step = -1
        self._auto_status = ("", "")
        return hands

    def start_new_session(self) -> bool:
        if self._busy or any(hand.busy for hand in self.hands.values()):
            return False
        self._repair_sides.clear()
        self._contact_pending_sides = None
        self._single_step = False
        for hand in self.hands.values():
            hand.start_new_session(enable_auto=False)
        with self._lock:
            self.auto_capture = True
            self._auto_stable_since = None
            self._auto_last_compute_attempt_s = None
            self._auto_last_step = -1
            self._capture_step_index = None
            self._error = ("", "")
            self.saved_paths = {}
            self._status = (
                "双手新标定会话已开始。请双手同时采集水平姿势。",
                "Dual-hand session started. Capture the level pose with both "
                "hands at once.")
        return True

    def capture_current_step(self) -> bool:
        self._finish_capture_attempt()
        if self._repair_sides:
            return self.hands[self._repair_sides[0]].capture_current_step()
        left = self.hands["left"]
        right = self.hands["right"]
        if (getattr(self, "_busy", False)
                or any(getattr(hand, "busy", False)
                       for hand in self.hands.values())):
            return False
        step_index = min(left.current_step, right.current_step)
        if any(hand.current_step != step_index
               and step_index not in hand.completed_steps
               for hand in self.hands.values()):
            self.report_error(L(
                "左右手步骤不同步，请返回当前步骤后重试。",
                "Left and right steps are out of sync. Return to the current "
                "step and retry."))
            self.auto_capture = False
            return False
        step = self._steps[step_index]
        # A completed side keeps its successful result while its partner is
        # retried. An explicit recapture after both succeeded reruns both sides.
        pending = self._pending_hands(step_index)
        if not pending:
            pending = dict(self.hands)
        # Check the entire pending pair before launching either side, including
        # the combined fist worker which invokes _execute_step directly.
        if any(hand.pose_wait_remaining() > 0.0 for hand in pending.values()):
            return False
        self._error = ("", "")
        self.saved_paths = {}

        if (step.flow == "fist" and step.trigger == MoCapCalibrateFistType.CAPTURE
                and not any(hand._direct_repair for hand in pending.values())):
            def capture_and_solve():
                captured = {}
                errors = []
                def capture(side, hand):
                    with hand._lock:
                        hand._error = ("", "")
                    try:
                        hand._execute_step(step_index, capture_only=True)
                        captured[side] = hand
                    except Exception as exc:
                        hand.report_error(str(getattr(exc, "user_message", None) or exc))
                        errors.append(f"{side}: {exc}")
                threads = [threading.Thread(target=capture, args=(side, hand), daemon=True)
                           for side, hand in pending.items()]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join()
                solve_failed = False
                with self._lock:
                    self._activity = "compute"
                    self._status = _operation_status("compute")
                for side, hand in pending.items():
                    if side not in captured:
                        continue
                    try:
                        hand._execute_step(step_index, solve_only=True)
                    except Exception as exc:
                        solve_failed = True
                        hand.report_error(str(getattr(exc, "user_message", None) or exc))
                        errors.append(f"{side}: {exc}")
                if solve_failed:
                    self.auto_capture = False
                    self._auto_stable_since = None
                if errors:
                    raise RuntimeError("\n".join(errors))
                if self._single_step:
                    self._single_step = False
                    self.auto_capture = False
            return self._start_worker(capture_and_solve, f"hand2mm-bimanual-fist-{step_index}",
                                      activity="capture")

        if left._is_compute_step(step):
            from common.calibration_workflow import step_id
            compute_identifier = step_id(step.flow, step.trigger)
            if compute_identifier == "contact_compute":
                def compute_in_parallel():
                    from algorithm.contact_compute import init_contact_worker
                    errors = {}
                    error_lock = threading.Lock()
                    self._contact_pending_sides = set(pending)
                    for hand in pending.values():
                        hand.completed_steps.discard(step_index)

                    def compute(side, hand, pool):
                        side_zh = "左手" if side == "left" else "右手"
                        side_en = "left hand" if side == "left" else "right hand"
                        with hand._lock:
                            hand._error = ("", "")
                        backend_hand = hand.backend.hand
                        previous_executor = getattr(backend_hand, "_contact_compute_executor", None)
                        try:
                            backend_hand._contact_compute_executor = pool
                            hand._execute_step(step_index)
                            with self._lock:
                                self._contact_pending_sides.discard(side)
                        except BaseException as exc:
                            detail = (str(getattr(exc, "user_message", None) or exc).strip()
                                      or exc.__class__.__name__)
                            hand.report_error(detail)
                            with error_lock:
                                errors[side] = L(
                                    "{side}计算失败：{detail}",
                                    "{side} computation failed: {detail}").format(
                                        side=side_zh if not is_en() else side_en,
                                        detail=detail)
                        finally:
                            backend_hand._contact_compute_executor = previous_executor

                    started = []
                    with self._lock:
                        self._status = (
                            "正在并行计算双手精细标定，请稍候…",
                            "Computing both hands' fine calibration in parallel; "
                            "please wait...")
                    # Workers receive only captured numeric data. Device ownership,
                    # state publication and Qt remain in this process. Spawn also
                    # avoids inheriting Qt/native-library locks on Linux.
                    # A one-hand retry already runs on a background thread.
                    workers = (ProcessPoolExecutor(
                        max_workers=2, mp_context=multiprocessing.get_context("spawn"),
                        initializer=init_contact_worker) if len(pending) == 2 else nullcontext(None))
                    with workers as pool:
                        try:
                            for side, hand in pending.items():
                                thread = threading.Thread(
                                    target=lambda side=side, hand=hand: compute(side, hand, pool),
                                    name=f"hand2mm-contact-compute-{side}", daemon=True)
                                thread.start()
                                started.append(thread)
                        finally:
                            for thread in started:
                                thread.join()
                    if errors:
                        raise RuntimeError("\n".join(
                            errors[side] for side in pending if side in errors))
                    self._contact_pending_sides = None
                    if self._single_step:
                        self._single_step = False
                        self.auto_capture = False
                    with self._lock:
                        self._status = (
                            "双手精细标定已并行计算完成，请继续下一步。",
                            "Both fine calibrations completed in parallel. "
                            "Continue to the next step.")

                return self._start_worker(
                    compute_in_parallel,
                    f"hand2mm-bimanual-compute-step-{step_index}",
                    pause_auto_on_error=True, activity="compute")

            def compute_sequentially():
                # Only contact_compute has been validated for concurrent
                # execution in two Python threads. Keep every other compute
                # step serialized here as a conservative boundary until its
                # concurrency behavior has been separately validated.
                errors = []
                for side, hand in pending.items():
                    side_zh = "左手" if side == "left" else "右手"
                    side_en = "left hand" if side == "left" else "right hand"
                    with self._lock:
                        self._status = (
                            f"正在计算{side_zh}标定，请稍候…",
                            f"Computing {side_en} calibration; please wait...")
                    with hand._lock:
                        hand._error = ("", "")
                    try:
                        hand._execute_step(step_index)
                    except Exception as exc:
                        detail = (str(getattr(exc, "user_message", None) or exc).strip()
                                  or exc.__class__.__name__)
                        hand.report_error(detail)
                        errors.append(L(
                            "{side}计算失败：{detail}",
                            "{side} computation failed: {detail}").format(
                                side=side_zh if not is_en() else side_en,
                                detail=detail))
                if errors:
                    raise RuntimeError("\n".join(errors))
                if self._single_step:
                    self._single_step = False
                    self.auto_capture = False
                with self._lock:
                    self._status = (
                        "双手计算完成，请继续下一步。",
                        "Both-hand computation completed. Continue to the next step.")

            return self._start_worker(
                compute_sequentially,
                f"hand2mm-bimanual-compute-step-{step_index}",
                pause_auto_on_error=True, activity="compute")

        # Capture steps must sample the two live streams at the same time, so
        # retain their existing parallel acquisition behavior.
        started = [hand.capture_current_step() for hand in pending.values()]
        self._capture_step_index = step_index
        if not all(started):
            self.report_error(L(
                "双手采集未能同时启动，请等待当前操作完成后重试。",
                "Both-hand capture could not start together. Wait for the "
                "current operation to finish and retry."))
            self._auto_stable_since = None
            return False
        return True

    def _finish_capture_attempt(self) -> None:
        """Settle simultaneous acquisition before another timer can retry it."""
        step_index = getattr(self, "_capture_step_index", None)
        if (step_index is None
                or any(hand.busy for hand in self.hands.values())):
            return
        self._capture_step_index = None
        if self._single_step and all(step_index in hand.completed_steps for hand in self.hands.values()):
            self._single_step = False
            self.auto_capture = False
            for hand in self.hands.values():
                hand._single_step = False
        if not all(step_index in hand.completed_steps
                   for hand in self.hands.values()):
            with self._lock:
                self._auto_stable_since = None
                self._auto_last_compute_attempt_s = None
                self._status = ("操作失败。", "Operation failed.")

    def _can_skip_current_step(self) -> bool:
        if self._busy or any(hand.busy for hand in self.hands.values()):
            return False
        hands = list(self.hands.values())
        index = len(self._steps) - 1
        return (all(hand.current_step == index and hand.connected and hand.session_started
                    and hand.backend is not None
                    and all(i in hand.completed_steps for i in range(index))
                    for hand in hands)
                and any(hand._can_skip_current_step() for hand in hands))

    def skip_current_step(self) -> bool:
        if not self._can_skip_current_step():
            return False
        pending = [hand for hand in self.hands.values() if hand._can_skip_current_step()]
        self.saved_paths = {}
        def work():
            for hand in pending:
                hand._error = ("", "")
                hand._skip_current_step()
        return self._start_worker(work, "hand2mm-bimanual-skip")

    def go_to_step(self, index: int) -> None:
        if self._busy or any(hand.busy for hand in self.hands.values()):
            return
        self._repair_sides.clear()
        self._contact_pending_sides = None
        self._capture_step_index = None
        self._error = ("", "")
        self.saved_paths = {}
        for hand in self.hands.values():
            hand.go_to_step(index)
            hand.auto_capture = False
        self._single_step = True
        self.auto_capture = True

    def repair_failed_steps(self) -> bool:
        if self._busy or any(hand.busy for hand in self.hands.values()):
            return False
        self._repair_sides = [side for side, hand in self.hands.items()
            if hand.backend is not None and (hand._failed_steps or
                getattr(hand.backend.hand.mano_state, "last_calibration_retry_steps", ()))]
        if not self._repair_sides:
            self.report_error("No failed gestures are available for repair")
            return False
        self._contact_pending_sides = None
        self.auto_capture = True
        return self.hands[self._repair_sides[0]].repair_failed_steps()

    def recompute_existing(self) -> bool:
        if self._busy or any(hand.busy for hand in self.hands.values()):
            return False
        self._contact_pending_sides = None
        def work():
            errors = []
            for side, hand in self.hands.items():
                try:
                    hand._repair_fist_completed = any(hand._steps[i].flow == "fist" for i in hand.completed_steps)
                    hand.saved_path = None
                    hand._recompute_existing()
                except Exception as exc:
                    hand.report_error(str(exc))
                    errors.append(f"{side}: {exc}")
            if errors:
                raise RuntimeError("\n".join(errors))
        self.saved_paths = {}
        return self._start_worker(work, "bimanual-calibration-recompute",
                                  pause_auto_on_error=True, activity="compute")

    def refresh_health(self) -> None:
        for hand in self.hands.values():
            hand.refresh_health()

    def reset_session(self) -> bool:
        if self._busy or any(hand.busy for hand in self.hands.values()):
            return False
        self._repair_sides.clear()
        self._contact_pending_sides = None
        self._single_step = False
        any_connected = False
        for hand in self.hands.values():
            any_connected = hand.reset_session() or any_connected
        self.saved_paths = {}
        self._capture_step_index = None
        self._auto_stable_since = None
        self._auto_last_compute_attempt_s = None
        self._auto_last_step = -1
        self._auto_status = ("", "")
        return any_connected

    def retranslate(self) -> None:
        for hand in self.hands.values():
            hand.retranslate()
        self._steps = self.hands["left"]._steps

    def shutdown(self) -> None:
        """Shut both hands down and forget them, so this is safe to repeat.

        The window holds references to the same controllers, so a second
        shutdown call must not reach an already-closed backend again.
        """
        hands, self.hands = dict(self.hands), {}
        for hand in hands.values():
            hand.shutdown()

    def save(self) -> bool:
        left = self.hands["left"]
        right = self.hands["right"]
        if not (left.complete and right.complete):
            raise RuntimeError(L(
                "保存前请完成所有标定步骤。",
                "Complete every calibration step before saving."))
        try:
            paths = self._output_paths()
            payloads = {side: hand.backend.build_payload() for side, hand in self.hands.items()}
            for payload in payloads.values():
                payload["tool"] = "imu_calibration_gui"
            saved = write_calibration_outputs(paths, payloads, force=self.replace_output)
            for hand in self.hands.values():
                hand.backend.hand.commit_parallel_adduct()
        except Exception as exc:
            self.report_error(str(exc))
            return False
        with self._lock:
            self.saved_paths = saved
            self._status = (
                f"双手标定保存成功：\n{saved['left']}\n{saved['right']}",
                f"Dual calibration saved:\n{saved['left']}\n{saved['right']}")
        return True

    # -- snapshot ------------------------------------------------------------
    def snapshot(self) -> dict:
        self._finish_capture_attempt()
        left = self.hands["left"].snapshot()
        right = self.hands["right"].snapshot()
        connected = left["connected"] and right["connected"]
        session = left["session_started"] and right["session_started"]
        busy = self._busy or left["busy"] or right["busy"]
        activity = _combined_activity([
            getattr(self, "_activity", None) if self._busy else None,
            *(hand.get("activity") for hand in (left, right) if hand["busy"])])
        complete = left["complete"] and right["complete"]
        progress = (left["progress"] + right["progress"]) / 2.0
        errors = [label + ": " + state["error"]
                  for label, state in ((L("左手", "Left hand"), left),
                                       (L("右手", "Right hand"), right))
                  if state["error"]]
        with self._lock:
            status_pair = self._status
            error_pair = self._error
        if errors:
            status = L("操作失败。", "Operation failed.")
        elif busy:
            status = L(*status_pair)
        elif connected and not session:
            status = L(
                "双手 16 个 IMU 已就绪。开始新的标定会话。",
                "Both hands have 16 IMUs ready. Start a new calibration session.")
        elif complete and not self.saved_paths:
            status = (L("左手", "Left hand") + ": " + left["status"] + "\n"
                      + L("右手", "Right hand") + ": " + right["status"])
        else:
            status = L(*status_pair)
        error = "\n".join(errors) if errors else L(*error_pair)
        return {
            "mode": "dual",
            "side": "dual",
            "output": self._output_text(),
            "connected": connected,
            "session_started": session,
            "current_step": (self.hands[self._repair_sides[0]].current_step
                             if self._repair_sides else min(left["current_step"], right["current_step"])),
            "completed_steps": left["completed_steps"] & right["completed_steps"],
            "skipped_steps": left["skipped_steps"] | right["skipped_steps"],
            "return_open_validation": {"left": left["return_open_validation"], "right": right["return_open_validation"]},
            "busy": busy,
            "activity": activity,
            "complete": complete,
            "progress": progress,
            "status": status,
            "error": error,
            "device_text": left["device_text"] + "\n" + right["device_text"],
            "imu_text": left["imu_text"] + "\n" + right["imu_text"],
            "motion_text": left["motion_text"] + "\n" + right["motion_text"],
            "stream_fps": (
                min(left["stream_fps"], right["stream_fps"]) if connected
                else 0.0),
            "firmware_version": left["firmware_version"],
            "saved_path": (
                "\n".join(str(path) for path in self.saved_paths.values())
                if self.saved_paths else ""),
            "auto_capture": self.auto_capture,
            "rms_threshold": self.rms_threshold,
            "auto_status": L(*self._auto_status),
            "left": self._hand_readiness("left"),
            "right": self._hand_readiness("right"),
        }

    # -- auto-capture gate ----------------------------------------------------
    def auto_capture_tick(self) -> None:
        """Joint capture gate: fire only when both hands are ready together."""
        self._finish_capture_attempt()
        if not self.auto_capture:
            self._auto_stable_since = None
            return
        if self._repair_sides:
            hand = self.hands[self._repair_sides[0]]
            if hand.busy:
                return
            if not hand._repair_queue:
                if hand._error != ("", ""):
                    self.auto_capture = False
                    self._repair_sides.clear()
                    self._contact_pending_sides = None
                    return
                self._repair_sides.pop(0)
                if not self._repair_sides:
                    self.auto_capture = False
                    return
                hand = self.hands[self._repair_sides[0]]
                if not hand.repair_failed_steps():
                    self.auto_capture = False
                    self._repair_sides.clear()
                    self._contact_pending_sides = None
                    return
            hand.auto_capture_tick()
            return
        left = self.hands["left"]
        right = self.hands["right"]
        if self._busy or left.busy or right.busy:
            self._auto_stable_since = None
            activity = _combined_activity([
                getattr(self, "_activity", None) if self._busy else None,
                *(getattr(hand, "_activity", None) for hand in (left, right) if hand.busy)])
            self._auto_status = _operation_status(activity)
            return
        if not (left.connected and right.connected
                and left.session_started and right.session_started):
            self._auto_stable_since = None
            return
        if left.complete and right.complete and not self._single_step:
            self.auto_capture = False
            self._auto_stable_since = None
            self._auto_status = ("双手标定已完成，请保存。", "Both calibrations are complete; save the results.")
            return

        step_index = min(left.current_step, right.current_step)
        if step_index != self._auto_last_step:
            self._auto_stable_since = None
            self._auto_last_compute_attempt_s = None
            self._auto_last_step = step_index

        step = self._steps[step_index]

        if (step_index == len(self._steps) - 1 and not self._single_step
                and all(step_index in hand.completed_steps for hand in self.hands.values())):
            self.auto_capture = False
            self._auto_status = ("当前步骤已完成，请修复其它提示的步骤。",
                                 "This step is complete; repair the other reported steps.")
            return

        if left._is_compute_step(step):
            now = time.monotonic()
            if (self._auto_last_compute_attempt_s is None
                    or now - self._auto_last_compute_attempt_s
                    >= _AUTO_COMPUTE_RETRY_S):
                self._auto_last_compute_attempt_s = now
                self.capture_current_step()
                from common.calibration_workflow import step_id
                if step_id(step.flow, step.trigger) == "contact_compute":
                    self._auto_status = (
                        "自动采集：正在并行计算左手和右手…",
                        "Auto-capture: computing left and right in parallel...")
                else:
                    self._auto_status = (
                        "自动采集：正在依次计算左手和右手…",
                        "Auto-capture: computing left then right...")
            else:
                self._auto_status = (
                    "自动采集：等待计算步骤完成…",
                    "Auto-capture: waiting for the compute step to finish...")
            return

        remaining = self.pose_wait_remaining()
        if remaining > 0.0:
            self._auto_stable_since = None
            self._auto_status = (
                f"双手先摆好目标姿势：{remaining:.1f} 秒后开始检测…",
                f"Match the pose with both hands: detection starts in {remaining:.1f}s...")
            return

        l_warm, l_rms, l_angle = (
            (True, True, True) if "left" not in self._pending_hands(step_index)
            else left.auto_capture_readiness())
        r_warm, r_rms, r_angle = (
            (True, True, True) if "right" not in self._pending_hands(step_index)
            else right.auto_capture_readiness())
        if l_warm and r_warm and l_rms and r_rms and l_angle and r_angle:
            now = time.monotonic()
            if self._auto_stable_since is None:
                self._auto_stable_since = now
            if now - self._auto_stable_since >= _AUTO_STABLE_DURATION_S:
                self._auto_stable_since = None
                self.capture_current_step()
                return
            self._auto_status = (
                "自动采集：双手保持当前姿势…",
                "Auto-capture: hold the pose with both hands...")
        else:
            self._auto_stable_since = None
            l_ok = l_warm and l_rms and l_angle
            r_ok = r_warm and r_rms and r_angle
            if not l_ok and not r_ok:
                self._auto_status = (
                    "自动采集：双手未就绪（RMS 或角度）…",
                    "Auto-capture: both hands not ready (RMS or angle)...")
            elif not l_ok:
                self._auto_status = (
                    "自动采集：左手未就绪…", "Auto-capture: left hand not ready...")
            else:
                self._auto_status = (
                    "自动采集：右手未就绪…", "Auto-capture: right hand not ready...")


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Qt GUI (zh/en) for HAND2mm STM32 16-IMU calibration.")
    parser.add_argument("--side", choices=("left", "right"), default="right")
    parser.add_argument("--calibration-workflow", choices=("full", "simplified"), default="simplified")
    parser.add_argument("--include-return-open", action="store_true")
    parser.add_argument("--lang", choices=("zh", "en"), default="zh",
                        help="Initial interface language (default: zh).")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--registry", type=Path,
                        default=PROJECT_ROOT / "config" / "glove_devices.json")
    parser.add_argument("--serial-port")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "calibration",
                        help="Directory used for GUI-selected JSON file names.")
    parser.add_argument("--force", action="store_true",
                        help="Allow replacement when --out already exists.")
    parser.add_argument("--fps", type=int)
    parser.add_argument("--startup-timeout", type=float, default=30.0)
    args = parser.parse_args(argv)
    if args.fps is not None and args.fps <= 0:
        parser.error("--fps must be positive")
    if args.startup_timeout <= 0:
        parser.error("--startup-timeout must be positive")
    try:
        validate_hand2mm_runtime()
    except RuntimeError as exc:
        parser.error(str(exc))
    args.include_parallel_adduct = True
    return args


def _separator() -> QFrame:
    line = QFrame()
    line.setFrameShape(QFrame.HLine)
    line.setFrameShadow(QFrame.Sunken)
    return line


class CalibrationWindow(QWidget):
    """Qt window: left control panel + right guided status/preview panel."""

    def __init__(self, controller: CalibrationController, args):
        super().__init__()
        self._controller = controller
        self._dual_controller: BimanualCalibrationController | None = None
        self._dual_mode = False
        self._args = args
        self._preview = CalibrationPosePreview()
        self._detected_serials: dict[str, str] = {}
        self._detected_ports: dict[str, str] = {}
        # 已连接的手套，键是 COM 端口。一只手套一个后端，连接本身记在这里，
        # 不看注册表：注册表说的是"以前插过什么"，不是"现在插着什么"。
        self._gloves: dict[str, dict] = {}
        # 连接在后台 worker 里完成，端口要等握手结束才能记进 _gloves。
        self._pending: list[tuple[CalibrationController, str | None]] = []
        self._secondary_connection_error = ""
        # 单手标定时真正参与的那一只（两只都插着时由用户选择）。
        self._participant_port: str | None = None
        # 同侧两只已经问过用户的那一组端口，避免每 120ms 重复弹窗。
        self._prompted_ports: frozenset[str] = frozenset()
        # 想要的模式："single" / "dual"。插着的手套一变就按判定结果重置，之后
        # 用户在模式下拉里改过的选择一直有效——一左一右也可以只标一只手。
        self._wanted_mode = "single"
        # 已连接集合的指纹，用来判断"手套变了没有"。
        self._glove_signature: frozenset = frozenset()
        # 用户点了双手但当前两只凑不成对时置位，判断栏据此说明原因。
        self._dual_denied = False
        self._shown_preview_key = None
        self._preview_bgr = None
        self._finished = False
        self._diagnostic_recorder = None
        self._diagnostic_hands = {}
        self._diagnostic_hooks = None

        self._build_ui()
        self._retranslate_ui()
        self._diagnostic_check.setChecked(True)
        self.refresh_devices()
        self._on_tick()

        self._timer = QTimer(self)
        self._timer.setInterval(120)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start()

    # -- construction helpers ----------------------------------------------
    def _heading(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setStyleSheet("color: #BECCEB; font-weight: 600;")
        return label

    def _muted(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setStyleSheet("color: #91AABF;")
        return label

    @staticmethod
    def _wrap(label: QLabel) -> None:
        label.setWordWrap(True)

    def _build_ui(self) -> None:
        self.setMinimumSize(820, 560)
        # Keep Chinese and English on one predictable face/size.  Without an
        # explicit common font Qt may swap to a different fallback face after
        # the text changes, which changes metrics and makes the layout appear
        # to jump even though no geometry was requested.
        self.setFont(QFont("Microsoft YaHei UI", 10))
        # Keep the first show wholly inside the usable desktop area.  A
        # 1366x768 laptop commonly has about 720px of usable height once the
        # taskbar is accounted for, so the old 900px initial window opened
        # below the screen edge.
        available = QApplication.primaryScreen().availableGeometry()
        self.resize(
            min(1120, max(820, int(available.width() * 0.95))),
            min(760, max(560, int(available.height() * 0.92))),
        )

        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 10, 12, 10)
        outer.setSpacing(8)

        # Top bar: title + subtitle + language toggle.
        top = QHBoxLayout()
        self._app_title = QLabel()
        self._app_title.setStyleSheet(
            "font-size: 17px; color: #69BEFF; font-weight: 600;")
        self._app_subtitle = self._muted("")
        top.addWidget(self._app_title)
        top.addWidget(self._app_subtitle)
        # 固件版本号最右一位识别出的手型：连接后在这里直接显示，不再让用户选。
        self._side_badge = QLabel()
        self._side_badge.setAlignment(Qt.AlignCenter)
        top.addWidget(self._side_badge)
        top.addStretch(1)
        self._lang_btn = QPushButton()
        self._lang_btn.clicked.connect(self._toggle_language)
        top.addWidget(self._lang_btn)
        outer.addLayout(top)

        # Both columns remain reachable on a notebook-sized window.  The
        # splitter replaces the fixed left width; each column scrolls vertically
        # rather than clipping buttons or preview/status content.
        main = QSplitter(Qt.Horizontal)
        main.setChildrenCollapsible(False)
        outer.addWidget(main, 1)

        # ---- left column ----
        left = QWidget()
        left.setMinimumWidth(320)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(5)

        self._device_heading = self._heading("")
        left_layout.addWidget(self._device_heading)

        self._detected_label = QLabel()
        left_layout.addWidget(self._detected_label)
        self._detected_combo = QComboBox()
        left_layout.addWidget(self._detected_combo)

        row = QHBoxLayout()
        self._refresh_btn = QPushButton()
        self._refresh_btn.clicked.connect(self.refresh_devices)
        row.addWidget(self._refresh_btn)
        self._disconnect_btn = QPushButton()
        self._disconnect_btn.clicked.connect(self._disconnect_all)
        row.addWidget(self._disconnect_btn)
        left_layout.addLayout(row)

        self._clear_btn = QPushButton()
        self._clear_btn.clicked.connect(self._clear_bindings)
        left_layout.addWidget(self._clear_btn)

        self._workflow_label = QLabel()
        left_layout.addWidget(self._workflow_label)
        self._workflow_combo = QComboBox()
        self._workflow_combo.addItem("", "full")
        self._workflow_combo.addItem("", "simplified")
        self._workflow_combo.setCurrentIndex(1 if getattr(self._args, "calibration_workflow", "simplified") == "simplified" else 0)
        left_layout.addWidget(self._workflow_combo)
        self._return_open_check = QCheckBox()
        self._return_open_check.setChecked(getattr(self._args, "include_return_open", False))
        left_layout.addWidget(self._return_open_check)
        self._parallel_adduct_check = QCheckBox()
        self._parallel_adduct_check.setChecked(getattr(self._args, "include_parallel_adduct", True))
        left_layout.addWidget(self._parallel_adduct_check)
        self._workflow_hint = self._muted("")
        self._wrap(self._workflow_hint)
        left_layout.addWidget(self._workflow_hint)
        self._workflow_combo.currentIndexChanged.connect(self._workflow_changed)
        self._return_open_check.toggled.connect(self._workflow_changed)
        self._parallel_adduct_check.toggled.connect(self._workflow_changed)

        self._mode_label = QLabel()
        left_layout.addWidget(self._mode_label)
        # 用户可选的模式。插着的手套一变，_sync_mode 会把它拨到判定出来的默认
        # 值（一左一右默认双手）；之后用户说了算——一左一右也允许只标一只手，
        # 两只同侧也可以再点一次"单手标定"重开选择框。接 activated 而不是
        # currentIndexChanged：程序自己拨动下拉不该当成用户操作，而用户重复选
        # 中同一项时也要能再次弹窗。
        self._mode_combo = QComboBox()
        self._mode_combo.addItem("", "single")
        self._mode_combo.addItem("", "dual")
        self._mode_combo.setCurrentIndex(0)
        self._mode_combo.activated.connect(self._mode_selected)
        left_layout.addWidget(self._mode_combo)
        self._pair_hint = self._muted("")
        self._wrap(self._pair_hint)
        left_layout.addWidget(self._pair_hint)

        self._binding_status = QLabel()
        self._wrap(self._binding_status)
        left_layout.addWidget(self._binding_status)

        self._connect_btn = QPushButton()
        self._connect_btn.clicked.connect(self._connect_selected)
        left_layout.addWidget(self._connect_btn)
        self._start_btn = QPushButton()
        self._start_btn.clicked.connect(self._start_calibration)
        left_layout.addWidget(self._start_btn)
        self._repair_btn = QPushButton()
        self._repair_btn.clicked.connect(lambda: self._active_controller().repair_failed_steps())
        left_layout.addWidget(self._repair_btn)
        self._recompute_btn = QPushButton()
        self._recompute_btn.clicked.connect(lambda: self._active_controller().recompute_existing())
        left_layout.addWidget(self._recompute_btn)
        self._diagnostic_check = QCheckBox()
        self._diagnostic_check.setChecked(False)
        self._diagnostic_check.toggled.connect(self._diagnostic_toggled)
        left_layout.addWidget(self._diagnostic_check)
        self._diagnostic_status = self._muted("")
        self._wrap(self._diagnostic_status)
        left_layout.addWidget(self._diagnostic_status)

        self._device_text = QLabel()
        left_layout.addWidget(self._device_text)
        self._firmware_text = QLabel()
        left_layout.addWidget(self._firmware_text)
        self._imu_text = QLabel()
        left_layout.addWidget(self._imu_text)
        self._fps_text = QLabel()
        left_layout.addWidget(self._fps_text)
        self._motion_text = QLabel()
        self._wrap(self._motion_text)
        left_layout.addWidget(self._motion_text)

        left_layout.addWidget(_separator())

        self._steps_heading = self._heading("")
        left_layout.addWidget(self._steps_heading)
        # 步骤列表放进可滚动区域：15 步时左侧栏高度不足，直接堆叠会压扁底部
        # （输出文件等）控件、甚至把字体挤到看不见。滚动区独占剩余高度，
        # 设备/模式/输出区块始终可见，步骤列表在空间不够时内部滚动。
        self._steps_scroll = QScrollArea()
        self._steps_scroll.setWidgetResizable(True)
        self._steps_scroll.setFrameShape(QFrame.NoFrame)
        self._steps_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        steps_container = QWidget()
        steps_layout = QVBoxLayout(steps_container)
        steps_layout.setContentsMargins(0, 0, 0, 0)
        steps_layout.setSpacing(3)
        self._step_buttons: list[QPushButton] = []
        for index in range(15):
            btn = QPushButton()
            btn.clicked.connect(
                lambda _checked=False, i=index: self._choose_step(i))
            self._step_buttons.append(btn)
            steps_layout.addWidget(btn)
        steps_layout.addStretch(1)
        self._steps_scroll.setWidget(steps_container)
        left_layout.addWidget(self._steps_scroll, 1)

        left_layout.addWidget(_separator())

        self._output_heading = self._heading("")
        left_layout.addWidget(self._output_heading)
        self._output_name_label = QLabel()
        left_layout.addWidget(self._output_name_label)
        self._output_name = QLineEdit()
        self._output_name.setText(self._controller.output.name)
        self._displayed_output = (self._controller, self._controller.output.name)
        left_layout.addWidget(self._output_name)
        self._output_path = QLabel()
        self._wrap(self._output_path)
        left_layout.addWidget(self._output_path)

        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QFrame.NoFrame)
        left_scroll.setWidget(left)
        main.addWidget(left_scroll)

        # ---- right column ----
        right = QWidget()
        right.setMinimumWidth(400)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(5)

        self._guided_heading = self._heading("")
        right_layout.addWidget(self._guided_heading)

        self._orientation_row = QHBoxLayout()
        self._orientation_guides = {
            side: CalibrationOrientationGuide(self._preview)
            for side in ("left", "right")
        }
        for guide in self._orientation_guides.values():
            guide.setMinimumHeight(290)
            guide.hide()
            self._orientation_row.addWidget(guide)
        right_layout.addLayout(self._orientation_row)

        self._preview_caption = self._muted("")
        right_layout.addWidget(self._preview_caption)
        self._preview_label = QLabel()
        self._preview_label.setMinimumSize(0, 180)
        self._preview_label.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(self._preview_label)
        self._compute_hint = QLabel()
        self._compute_hint.setStyleSheet("color: #5ADCFF; font-weight: 600;")
        self._compute_hint.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(self._compute_hint)
        self._pose_wait_label = QLabel()
        self._pose_wait_label.setStyleSheet("color: #EBC85A; font-weight: 600;")
        self._wrap(self._pose_wait_label)
        right_layout.addWidget(self._pose_wait_label)

        self._angle_heading = self._heading("")
        right_layout.addWidget(self._angle_heading)
        self._angle_readout = QLabel()
        self._wrap(self._angle_readout)
        right_layout.addWidget(self._angle_readout)
        self._angle_history = QLabel()
        self._wrap(self._angle_history)
        right_layout.addWidget(self._angle_history)

        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        right_layout.addWidget(self._progress)

        self._step_counter = QLabel()
        right_layout.addWidget(self._step_counter)
        self._step_title = QLabel()
        self._step_title.setStyleSheet("color: #69BEFF; font-weight: 600;")
        right_layout.addWidget(self._step_title)

        self._instruction_heading = self._heading("")
        right_layout.addWidget(self._instruction_heading)
        self._instruction = QLabel()
        self._wrap(self._instruction)
        right_layout.addWidget(self._instruction)

        self._requirement_heading = self._heading("")
        right_layout.addWidget(self._requirement_heading)
        self._hold = QLabel()
        self._wrap(self._hold)
        right_layout.addWidget(self._hold)

        self._auto_row = QHBoxLayout()
        self._auto_capture_check = QCheckBox()
        self._auto_capture_check.toggled.connect(self._auto_capture_changed)
        self._auto_capture_check.setChecked(self._controller.auto_capture)
        self._auto_row.addWidget(self._auto_capture_check)
        self._rms_threshold_label = QLabel()
        self._rms_threshold_label.setStyleSheet("color: #BECCEB;")
        self._auto_row.addWidget(self._rms_threshold_label)
        self._rms_threshold_spin = QDoubleSpinBox()
        self._rms_threshold_spin.setRange(0.1, 5.0)
        self._rms_threshold_spin.setSingleStep(0.1)
        self._rms_threshold_spin.setDecimals(1)
        self._rms_threshold_spin.setValue(self._controller.rms_threshold)
        self._rms_threshold_spin.setSuffix("°")
        self._rms_threshold_spin.valueChanged.connect(self._rms_threshold_changed)
        self._auto_row.addWidget(self._rms_threshold_spin)
        self._auto_row.addStretch(1)
        right_layout.addLayout(self._auto_row)

        self._action_btn = QPushButton()
        self._action_btn.clicked.connect(self._capture_step)
        right_layout.addWidget(self._action_btn)
        self._skip_btn = QPushButton()
        self._skip_btn.clicked.connect(self._skip_step)
        right_layout.addWidget(self._skip_btn)

        self._auto_status_label = self._muted("")
        self._wrap(self._auto_status_label)
        right_layout.addWidget(self._auto_status_label)

        self._dual_readiness = self._muted("")
        self._wrap(self._dual_readiness)
        right_layout.addWidget(self._dual_readiness)

        self._status_heading = self._heading("")
        right_layout.addWidget(self._status_heading)
        self._status_text = QLabel()
        self._wrap(self._status_text)
        right_layout.addWidget(self._status_text)
        self._error_text = QLabel()
        self._error_text.setTextFormat(Qt.PlainText)
        self._error_text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self._error_text.setStyleSheet("color: #FF6969;")
        self._wrap(self._error_text)
        right_layout.addWidget(self._error_text)

        self._replace_check = QCheckBox()
        self._replace_check.setChecked(self._controller.replace_output)
        self._replace_check.toggled.connect(self._replace_changed)
        right_layout.addWidget(self._replace_check)

        self._save_btn = QPushButton()
        self._save_btn.clicked.connect(self._save)
        right_layout.addWidget(self._save_btn)

        self._done_btn = QPushButton()
        self._done_btn.clicked.connect(self._return_to_main)
        right_layout.addWidget(self._done_btn)

        self._footer = self._muted("")
        self._wrap(self._footer)
        right_layout.addWidget(self._footer)

        # Put the action and pose instruction before the large visual guide so
        # they remain readable on a laptop without scrolling past two images.
        leading_widgets = (
            self._step_counter, self._step_title, self._instruction,
            self._hold, self._pose_wait_label, self._action_btn, self._skip_btn,
        )
        for offset, widget in enumerate(leading_widgets, start=1):
            right_layout.removeWidget(widget)
            right_layout.insertWidget(offset, widget)
        self._instruction_heading.hide()
        self._requirement_heading.hide()

        right_layout.addStretch(1)
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setFrameShape(QFrame.NoFrame)
        right_scroll.setWidget(right)
        main.addWidget(right_scroll)
        main.setStretchFactor(0, 0)
        main.setStretchFactor(1, 1)
        main.setSizes([390, 700])

    def _retranslate_ui(self) -> None:
        self.setWindowTitle(versioned_window_title(
            L("Stouch Glove标定程序", "Stouch Glove Calibration")))
        self._app_title.setText(
            L("Stouch Glove标定程序", "Stouch Glove Calibration"))
        self._app_subtitle.setText(
            L("指根朝向、IMU 安装与指尖接触标定。",
              "Root orientation, IMU installation, and fingertip-contact "
              "calibration."))
        self._lang_btn.setText(L("English", "中文"))
        self._device_heading.setText(L("设备", "Device"))
        self._detected_label.setText(L("检测到的设备", "Detected Device"))
        self._refresh_btn.setText(L("刷新设备", "Refresh Devices"))
        self._disconnect_btn.setText(L("断开手套", "Disconnect Gloves"))
        self._clear_btn.setText(L("清除所有绑定", "Clear All Bindings"))
        self._workflow_label.setText(L("标定流程", "Calibration workflow"))
        self._workflow_combo.setItemText(0, L("完整流程", "Full workflow"))
        self._workflow_combo.setItemText(1, L("简化流程", "Simplified workflow"))
        self._return_open_check.setText(L("末尾增加平展验证", "Include final open-hand verification"))
        self._parallel_adduct_check.setText(L("进行并指标定", "Include finger-adduction calibration"))
        self._workflow_hint.setText(L("不选择末尾验证时结果标记为未验证。", "Without the final check, the result is marked unverified."))
        self._mode_label.setText(L("标定模式", "Calibration Mode"))
        self._mode_combo.setItemText(0, L("单手标定", "Single Hand"))
        self._mode_combo.setItemText(1, L("双手标定", "Dual Hand"))
        self._connect_btn.setText(L("连接手套", "Connect Glove"))
        self._start_btn.setText(L("开始新标定", "Start New Calibration"))
        self._repair_btn.setText(L("重采有问题部分", "Recapture failed gestures"))
        self._recompute_btn.setText(L("重新计算已有采样", "Recompute existing captures"))
        self._diagnostic_check.setText(L("录制标定诊断", "Record calibration diagnostics"))
        self._steps_heading.setText(L("标定步骤", "Calibration Steps"))
        self._output_heading.setText(L("输出文件", "Output File"))
        self._output_name_label.setText(L("JSON 文件名", "JSON File Name"))
        self._guided_heading.setText(L("引导式标定", "Guided Calibration"))
        self._angle_heading.setText(L("实时指根角度", "Live Root Angle"))
        self._instruction_heading.setText(L("姿势说明", "Pose Instruction"))
        self._requirement_heading.setText(L("采集要求", "Capture Requirement"))
        self._status_heading.setText(L("状态", "Status"))
        self._auto_capture_check.setText(
            L("自动采集", "Auto-capture"))
        self._rms_threshold_label.setText(
            L("RMS 阈值", "RMS threshold"))
        self._replace_check.setText(
            L("若所选输出文件已存在则替换",
              "Replace the selected output file if it already exists"))
        self._skip_btn.setText(L("跳过平展验证", "Skip Open Verification"))
        self._save_btn.setText(L("保存标定", "Save Calibration"))
        self._done_btn.setText(L("返回", "Back"))
        self._footer.setText(
            L("本界面会生成独立的标定 JSON 文件，绝不修改 config.json。",
              "The GUI writes an independent calibration JSON file and never "
              "modifies config.json."))

    # -- language switching -------------------------------------------------
    def _toggle_language(self) -> None:
        set_lang("zh" if is_en() else "en")
        # Step titles are resolved when the step list is built, so every hand
        # the window owns has to rebuild its own list -- not just the first.
        for glove_controller in self._glove_controllers():
            glove_controller.retranslate()
        if self._dual_controller is not None:
            self._dual_controller.retranslate()
        # Force the preview caption + "compute step" hint to retranslate too;
        # otherwise _apply_preview skips them until the current step changes.
        self._shown_preview_key = None
        self._retranslate_ui()
        self._on_tick()

    # -- handlers ------------------------------------------------------------
    def _glove_controllers(self) -> list[CalibrationController]:
        """Every hand controller the window owns, each listed exactly once.

        The first glove reuses the controller built at startup, so the list is
        not simply the rows of ``self._gloves``.
        """
        controllers = [record["controller"] for record in self._gloves.values()]
        if self._controller not in controllers:
            controllers.append(self._controller)
        return controllers

    def _owned_controllers(self) -> list[CalibrationController]:
        """Every controller to shut down: the connected gloves plus any connect
        still in flight, each listed exactly once."""
        controllers = self._glove_controllers()
        for pending, _port in self._pending:
            if not any(existing is pending for existing in controllers):
                controllers.append(pending)
        return controllers

    def _apply_ui_settings(self, controller) -> None:
        """Push the window's capture settings onto a controller just taken on."""
        controller.auto_capture = self._auto_capture_check.isChecked()
        controller.rms_threshold = float(self._rms_threshold_spin.value())
        controller.replace_output = self._replace_check.isChecked()
        controller._auto_stable_since = None
        self._apply_parallel_adduct_choice(controller)

    def _apply_parallel_adduct_choice(self, controller) -> None:
        """Skip adduct capture and leave that JSON section empty when unchecked."""
        enabled = bool(getattr(controller.args, "include_parallel_adduct", True))
        hand = getattr(getattr(controller, "backend", None), "hand", None)
        if hand is None:
            return
        hand.include_parallel_adduct = enabled
        if not enabled:
            hand._pending_adduct = None

    def _workflow_changed(self, *_args) -> None:
        # Keep the selected plan stable while acquisition or computation runs.
        if self._pending or any(c.busy for c in self._owned_controllers()) or (self._dual_controller is not None and self._dual_controller._busy):
            for widget in (self._workflow_combo, self._return_open_check, self._parallel_adduct_check):
                widget.blockSignals(True)
            self._workflow_combo.setCurrentIndex(1 if getattr(self._args, "calibration_workflow", "simplified") == "simplified" else 0)
            self._return_open_check.setChecked(getattr(self._args, "include_return_open", False))
            self._parallel_adduct_check.setChecked(getattr(self._args, "include_parallel_adduct", True))
            for widget in (self._workflow_combo, self._return_open_check, self._parallel_adduct_check):
                widget.blockSignals(False)
            return
        self._args.calibration_workflow = self._workflow_combo.currentData()
        self._args.include_return_open = self._return_open_check.isChecked()
        self._args.include_parallel_adduct = self._parallel_adduct_check.isChecked()
        for controller in self._owned_controllers():
            controller.args.calibration_workflow = self._args.calibration_workflow
            controller.args.include_return_open = self._args.include_return_open
            controller.args.include_parallel_adduct = self._args.include_parallel_adduct
            self._apply_parallel_adduct_choice(controller)
            if controller.backend is not None:
                controller.backend.hand.set_calibration_workflow(
                    self._args.calibration_workflow,
                    include_return_open=self._args.include_return_open)
            controller.session_started = False
            controller.saved_path = None
            controller._repair_queue.clear()
            controller._failed_steps.clear()
            controller._failure_tracking = False
            controller._direct_repair = False
            controller._single_step = False
            controller.current_step = 0
            controller.completed_steps.clear()
            controller.skipped_steps.clear()
            controller.reset_pose_wait()
            controller.retranslate()
        if self._dual_controller is not None:
            self._dual_controller.retranslate()
            self._dual_controller.saved_paths = {}
            self._dual_controller._repair_sides.clear()
            self._dual_controller._single_step = False
            self._dual_controller._capture_step_index = None
        self._shown_preview_key = None
        self._apply_snapshot(self._active_controller().snapshot())

    def _replace_changed(self, checked: bool) -> None:
        for controller in self._glove_controllers():
            controller.replace_output = bool(checked)
        if self._dual_controller is not None:
            self._dual_controller.replace_output = bool(checked)

    def _auto_capture_changed(self, checked: bool) -> None:
        value = bool(checked)
        for controller in self._glove_controllers():
            controller.auto_capture = value
            controller._auto_stable_since = None
        if self._dual_controller is not None:
            self._dual_controller.auto_capture = value
            self._dual_controller._auto_stable_since = None
            self._dual_controller._auto_last_compute_attempt_s = None

    def _rms_threshold_changed(self, value: float) -> None:
        for controller in self._glove_controllers():
            controller.rms_threshold = float(value)
        if self._dual_controller is not None:
            self._dual_controller.rms_threshold = float(value)

    def _active_controller(self):
        if self._dual_mode:
            return self._dual_controller
        record = self._gloves.get(self._participant_port or "")
        return record["controller"] if record is not None else self._controller

    def _classify_connected(self) -> dict:
        """What the gloves that are up right now add up to."""
        return classify_glove_set(
            [(port, record["side"]) for port, record in self._gloves.items()])

    def _set_mode_readout(self) -> None:
        """Show the mode in force, snapping the combo back when it cannot hold."""
        self._mode_combo.blockSignals(True)
        self._mode_combo.setCurrentIndex(1 if self._dual_mode else 0)
        self._mode_combo.blockSignals(False)
        selected_output = (self._active_controller(), self._active_controller_output_name())
        if selected_output != self._displayed_output:
            self._output_name.setText(selected_output[1])
            self._displayed_output = selected_output

    def _mode_selected(self, index: int) -> None:
        """Apply the mode the user picked from the combo.

        Dual-hand needs a left+right pair; asking for it without one is refused
        out loud rather than silently ignored.  Picking single-hand while two
        gloves are up re-opens the picker, so the participant can be changed
        without unplugging anything.
        """
        wanted = self._mode_combo.itemData(index)
        result = self._classify_connected()
        if wanted == "dual" and result["mode"] != "dual":
            self._dual_denied = True
            self._set_mode_readout()
            self._update_mode_hint(result)
            return
        self._dual_denied = False
        self._wanted_mode = wanted
        if wanted == "single" and len(self._gloves) >= 2:
            # Forget the "already asked" guard so _sync_mode asks again.
            self._prompted_ports = frozenset()
        self._sync_mode()

    def _glove_descriptor(self, port: str, with_serial: bool = False) -> str:
        """`COM35 · USB · 左手` -- what the user needs to tell two gloves apart."""
        record = self._gloves.get(port) or {}
        parts = [str(port)]
        transport = str(record.get("transport") or "").strip()
        if transport:
            parts.append(transport)
        parts.append(hand_side_label(record.get("side")))
        text = " · ".join(parts)
        if with_serial:
            serial = str(record.get("serial") or "").strip()
            if serial:
                text += L("（序列号 {serial}）",
                          " (serial {serial})").format(serial=serial)
        return text

    def _active_controller_output_name(self) -> str:
        controller = self._active_controller()
        if self._dual_mode:
            return controller._pair_base + ".json"
        return controller.output.name

    def _start_calibration(self) -> None:
        self._active_controller().start_new_session()

    def _capture_step(self) -> None:
        self._active_controller().capture_current_step()

    def _skip_step(self) -> None:
        self._active_controller().skip_current_step()

    def _choose_step(self, index: int) -> None:
        self._active_controller().go_to_step(index)

    def _save(self) -> None:
        controller = self._active_controller()
        try:
            controller.set_output_filename(self._output_name.text())
        except (RuntimeError, ValueError) as exc:
            controller.report_error(str(exc))
            return
        controller.save()

    def _return_to_main(self) -> None:
        """Close the calibration window and hand control back to the main
        program (the launcher reopens the calibration-file selector)."""
        self._finished = True
        self.close()

    def refresh_devices(self) -> None:
        """Re-enumerate the USB gloves without disturbing the connected ones.

        Refreshing used to tear the backend down, which made a second glove
        impossible to connect: pressing Refresh to see the new device cost you
        the one already running.  Ports that are open are therefore left out of
        the list and stay connected -- "Disconnect Gloves" is what closes them.
        """
        connected_ports = set(self._gloves) | {
            port for _controller, port in self._pending if port}
        try:
            options = detected_glove_options()
            self._detected_serials = {
                label: serial for label, serial, _port in options}
            self._detected_ports = {
                label: port for label, _serial, port in options}
            free = [
                (label, serial, port) for label, serial, port in options
                if port not in connected_ports]
            labels = [label for label, _serial, _port in free] or [
                L("未检测到 STM32 手套", "No STM32 gloves detected")]
            self._detected_combo.clear()
            for label in labels:
                self._detected_combo.addItem(label)
            bindings = glove_serial_bindings(Path(self._args.registry))
            intro = (
                L("检测到 {n} 个 STM32 手套。", "Detected {n} STM32 glove(s).")
                .format(n=len(options))
                if options else
                L("未检测到 STM32 手套。", "No STM32 gloves detected."))
            self._binding_status.setText(
                intro + " " + L("绑定：", "Bindings: ")
                + format_glove_bindings(bindings))
        except Exception as exc:
            _record_calibration_failure(self._controller, "device_refresh", str(exc), sys.exc_info())
            self._detected_serials = {}
            self._detected_ports = {}
            self._detected_combo.clear()
            self._detected_combo.addItem(
                L("未检测到 STM32 手套", "No STM32 gloves detected"))
            self._binding_status.setText(
                L("设备刷新失败：{exc}", "Device refresh failed: {exc}")
                .format(exc=exc))
        self._sync_mode()

    def _disconnect_all(self) -> None:
        """Close every connected glove and return to a clean slate."""
        if not (self._gloves or self._pending):
            return
        answer = QMessageBox.question(
            self,
            L("断开手套", "Disconnect Gloves"),
            L("确定要断开当前已连接的手套吗？未保存的标定进度会丢失。",
              "Disconnect the connected gloves? Unfinished calibration "
              "progress is lost."),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        self._detach_diagnostics()
        self._drop_dual_pair()
        for record in self._gloves.values():
            record["controller"].release_from_dual()
            record["controller"].reset_session()
        self._gloves.clear()
        self._secondary_connection_error = ""
        self._participant_port = None
        self._prompted_ports = frozenset()
        self._glove_signature = frozenset()
        self._wanted_mode = "single"
        self._dual_denied = False
        self.refresh_devices()

    def _drop_dual_pair(self) -> None:
        """Return the pair to the window and stop coordinating it."""
        if self._dual_controller is None:
            self._dual_mode = False
            return
        hands = self._dual_controller.detach()
        self._dual_controller = None
        self._dual_mode = False
        for hand in hands.values():
            hand.release_from_dual()
            # A hand that goes back to single-hand calibration has to gate its
            # own capture again, at whatever the checkbox says right now.
            self._apply_ui_settings(hand)

    def _sync_mode(self) -> None:
        """Match the mode to the gloves that are up, honouring the user's pick.

        Runs on every tick and only acts when the answer changes, so a pair is
        adopted (or returned) exactly once per connect, unplug, or disconnect.
        Whenever the connected set changes, the mode resets to what the firmware
        sides add up to: a fresh left+right pair defaults to dual-hand, anything
        else -- one glove, two gloves naming the same hand, a glove naming no
        hand -- defaults to single-hand.  Between such changes the user's own
        choice stands, so a left+right pair may still be calibrated one hand at
        a time.
        """
        result = self._classify_connected()
        signature = frozenset(
            (port, record["side"]) for port, record in self._gloves.items())
        if signature != self._glove_signature:
            self._glove_signature = signature
            self._wanted_mode = (
                "dual" if result["mode"] == "dual" else "single")
            self._dual_denied = False
        want_dual = self._wanted_mode == "dual" and result["mode"] == "dual"
        if want_dual and not self._dual_mode:
            self._adopt_pair(result["pair"])
        elif not want_dual and self._dual_mode:
            self._drop_dual_pair()
        ports = list(self._gloves)
        if self._participant_port not in ports:
            self._participant_port = ports[0] if ports else None
        self._set_mode_readout()
        self._update_mode_hint(result)
        self._maybe_ask_participant()

    def _adopt_pair(self, pair: dict[str, str]) -> None:
        """Hand both connected hands to a dual coordinator, without reconnecting."""
        controller = BimanualCalibrationController(self._args)
        controller._diagnostic_recorder = self._diagnostic_recorder
        controller.adopt({
            side: self._gloves[port]["controller"]
            for side, port in pair.items()})
        controller.replace_output = self._replace_check.isChecked()
        controller.rms_threshold = float(self._rms_threshold_spin.value())
        controller.auto_capture = self._auto_capture_check.isChecked()
        controller._auto_stable_since = None
        self._dual_controller = controller
        self._dual_mode = True

    def _update_mode_hint(self, result: dict) -> None:
        """Say what the connected set adds up to, and what stands in the way."""
        ports = list(self._gloves)
        if not ports:
            text = L(
                "未连接手套。连接后由固件版本号报告的手型决定单/双手标定。",
                "No glove connected. The hand named by the firmware version "
                "decides single- or dual-hand calibration.")
        elif self._dual_mode:
            text = L(
                "已识别一左一右，可进行双手标定。",
                "One left and one right detected; dual-hand calibration is "
                "available.")
        elif len(ports) == 1:
            text = L(
                "已连接 1 只手套（{device}）：单手标定。",
                "1 glove connected ({device}): single-hand calibration."
            ).format(device=self._glove_name(ports[0]))
        else:
            participant = (self._participant_port
                           if self._participant_port in ports else ports[0])
            idle = [port for port in ports if port != participant]
            text = L(
                "已连接 2 只手套：{active} 参与标定，{idle} 未参与标定。",
                "2 gloves connected: {active} is calibrating, {idle} is not."
            ).format(active=self._glove_descriptor(participant),
                     idle=_join_list(
                         [self._glove_descriptor(port) for port in idle]))
            if result["unnamed"]:
                text += " " + L(
                    "{port} 的固件未标明手型，无法组成左右手对；"
                    "双手标定需要一左一右。",
                    "{port} firmware names no hand, so a left+right pair "
                    "cannot be confirmed; dual-hand calibration needs one of "
                    "each.").format(port=_join_list(
                        [self._glove_name(port) for port in result["unnamed"]]))
            elif result["duplicates"]:
                text += " " + L(
                    "两只都是{side}，无法组成左右手对。",
                    "Both gloves are {side}; a left+right pair needs one of "
                    "each.").format(
                        side=hand_side_label(self._gloves[participant]["side"]))
        if self._dual_denied:
            text = L("无法切到双手标定：", "Cannot switch to dual-hand "
                     "calibration: ") + text
        if self._pending:
            port = self._pending[0][1] or L("(按注册表)", "(from the registry)")
            text += " " + L("正在连接 {port}…", "Connecting {port}...").format(
                port=port)
        self._pair_hint.setText(text)

    def _glove_name(self, port: str) -> str:
        """The user-facing name of a connected glove: its serial, else the port."""
        record = self._gloves.get(port) or {}
        return str(record.get("serial") or port)

    def _maybe_ask_participant(self) -> None:
        """Ask which glove calibrates whenever single-hand runs with two up.

        That covers both cases: two gloves that cannot form a left+right pair,
        and a pair the user chose to calibrate one hand at a time.
        """
        if self._dual_mode or len(self._gloves) < 2:
            self._prompted_ports = frozenset()
            return
        ports = frozenset(self._gloves)
        if ports == self._prompted_ports:
            return
        self._prompted_ports = ports
        # A modal dialog cannot run inside the tick: it spins a nested event
        # loop while this tick is still on the stack. Queue it instead.
        QTimer.singleShot(0, self._ask_participant)

    def _ask_participant(self) -> None:
        """Let the user pick which of the connected gloves this run calibrates."""
        if self._dual_mode or len(self._gloves) < 2:
            return
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Question)
        box.setWindowTitle(versioned_window_title(
            L("选择参与标定的手套", "Choose the Glove to Calibrate")))
        result = self._classify_connected()
        if result["duplicates"]:
            port = result["duplicates"][0]
            box.setText(L(
                "检测到两只{side}，只能单手标定。请选择参与标定的那一只：",
                "Two {side} gloves detected, so this run calibrates one hand at "
                "a time. Choose the glove to calibrate:"
            ).format(side=hand_side_label(self._gloves[port]["side"])))
        elif result["unnamed"]:
            box.setText(L(
                "两只手套里有一支的固件未标明手型，无法组成左右手对。"
                "请选择本次标定使用的那一只：",
                "One of the two gloves' firmware names no hand, so a left+right "
                "pair cannot be confirmed. Choose the glove to calibrate:"))
        else:
            box.setText(L(
                "已连接一左一右两只手套，本次进行单手标定。"
                "请选择参与标定的那一只：",
                "A left and a right glove are connected and this run calibrates "
                "one hand at a time. Choose the glove to calibrate:"))
        # The port, the transport and the hand are on every button, because
        # those are what tell two plugged-in gloves apart at a glance.
        box.setInformativeText(_join_list(
            [self._glove_descriptor(port, with_serial=True)
             for port in self._gloves]))
        buttons = {}
        for port in self._gloves:
            buttons[box.addButton(self._glove_descriptor(port),
                                  QMessageBox.AcceptRole)] = port
        box.exec()
        chosen = buttons.get(box.clickedButton())
        if chosen is not None:
            self._participant_port = chosen

    def _clear_bindings(self) -> None:
        answer = QMessageBox.question(
            self,
            L("清除所有绑定", "Clear all bindings"),
            L("确定要清除所有已记住的手套序列号吗？标定文件不会被删除。",
              "Clear every remembered glove serial? Calibration files are kept."),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        try:
            path = clear_glove_bindings(Path(self._args.registry))
            bindings = glove_serial_bindings(Path(self._args.registry))
            # Clear first, then re-render: refresh_devices rewrites the binding
            # status line, and this confirmation is what the user has to see.
            self.refresh_devices()
            self._binding_status.setText(
                L("已清除所有绑定记录（{path}）。",
                  "Cleared all binding records ({path}).").format(path=path)
                + " " + format_glove_bindings(bindings))
        except Exception as exc:
            _record_calibration_failure(self._controller, "clear_bindings", str(exc), sys.exc_info())
            self._binding_status.setText(
                L("清除绑定失败：{exc}", "Clearing bindings failed: {exc}")
                .format(exc=exc))

    def _connect_selected(self) -> None:
        """Connect one more glove and let the firmware name the hand.

        Every press opens one additional COM port, so two gloves can be brought
        up one after the other -- pressing Connect used to lock the button until
        the window was refreshed, which tore the first glove down.  What the
        two gloves add up to (single- or dual-hand) is decided afterwards, in
        ``_sync_mode``, from the sides their firmware reports.

        The device combo is only a preference: with nothing selected the first
        free glove is used, so plugging one glove in and pressing Connect is the
        whole flow.  Opening the port through the live serial list (rather than
        the registry) also avoids a confusing failure when a replacement board
        has a new USB serial number that is not yet in ``glove_devices.json``.
        """
        if len(self._gloves) >= 2 or self._pending:
            return
        self._secondary_connection_error = ""
        label = self._detected_combo.currentText()
        serial_number = self._detected_serials.get(label)
        if serial_number is None and self._detected_serials:
            serial_number = next(iter(self._detected_serials.values()))
        # Prefer a fresh lookup by serial (the combo may be a refresh old), and
        # fall back to the port recorded with the listed option.
        selected_port = detected_glove_port(serial_number) \
            if serial_number else None
        if selected_port is None:
            selected_port = self._detected_ports.get(label)
        if selected_port is not None and selected_port in self._gloves:
            self._binding_status.setText(
                L("{port} 已经连接。", "{port} is already connected.")
                .format(port=selected_port))
            return
        controller = (self._controller if not self._is_claimed(self._controller)
                      else CalibrationController(self._args))
        controller._diagnostic_recorder = self._diagnostic_recorder
        self._apply_ui_settings(controller)
        self._pending.append((controller, selected_port))
        if selected_port:
            controller.connect(serial_port=selected_port)
        else:
            # Preserve the normal registry-based path when no live device is
            # available so the resulting error still contains diagnostics.
            controller.connect()

    def _is_claimed(self, controller) -> bool:
        """True when a controller is already connected or connecting."""
        if any(record["controller"] is controller
               for record in self._gloves.values()):
            return True
        return any(pending is controller for pending, _port in self._pending)

    def _promote_pending_gloves(self) -> None:
        """Move finished connects into the connected set, keyed by COM port."""
        remaining = []
        for controller, port in self._pending:
            if not controller.connected:
                if controller.busy:
                    remaining.append((controller, port))
                elif self._gloves:
                    error = controller.snapshot()["error"]
                    if error:
                        device = port or L("第二只手套", "second glove")
                        self._secondary_connection_error = L(
                            "连接 {device} 失败：{error}", "Could not connect {device}: {error}"
                        ).format(device=device, error=error)
                continue
            backend = controller.backend
            resolved = (port
                        or getattr(getattr(backend, "hand_config", None),
                                   "serial_port", "")
                        or f"auto:{id(controller)}")
            self._gloves[resolved] = {
                "controller": controller,
                "serial": str(getattr(backend, "bound_serial", "")
                              or "").strip().upper(),
                "side": controller.locked_side,
                # Read now, while the port is still enumerated: a glove behind
                # a Bluetooth dongle enumerates as the dongle's own CDC port.
                "transport": glove_transport_label(resolved),
            }
            if self._participant_port is None:
                self._participant_port = resolved
            self._forget_detected_port(resolved)
        self._pending = remaining

    def _forget_detected_port(self, port: str) -> None:
        """Drop a now-connected port from the device list and select the next.

        Without this the combo would keep offering the glove that is already
        up, and the second press of "Connect Glove" would aim at it and quietly
        do nothing.  The list is edited in place rather than re-enumerated: this
        runs on the tick, and re-scanning the USB bus there is not worth it.
        """
        for label in [label for label, detected in self._detected_ports.items()
                      if detected == port]:
            self._detected_ports.pop(label, None)
            self._detected_serials.pop(label, None)
            index = self._detected_combo.findText(label)
            if index >= 0:
                self._detected_combo.removeItem(index)
        if self._detected_combo.count() == 0:
            self._detected_combo.addItem(
                L("未检测到 STM32 手套", "No STM32 gloves detected"))

    def _detach_diagnostics(self) -> None:
        for hand in self._diagnostic_hands.values():
            hand.set_calibration_diagnostic_sink(None)
        self._diagnostic_hands.clear()

    def _diagnostic_toggled(self, enabled: bool) -> None:
        if not enabled:
            if self._diagnostic_hooks is not None:
                self._diagnostic_hooks.close()
                self._diagnostic_hooks = None
            self._detach_diagnostics()
            if self._diagnostic_recorder is not None:
                self._diagnostic_recorder.stop()
            return
        try:
            from gui.calibration_diagnostics import CalibrationDiagnosticRecorder
            if self._diagnostic_recorder is None:
                self._diagnostic_recorder = CalibrationDiagnosticRecorder()
            directory = self._controller.output.parent / "diagnostics"
            path = self._diagnostic_recorder.start(directory, rate_hz=4.0,
                metadata={"description": "downsampled calibration diagnostic"})
            status = self._diagnostic_recorder.status
            if not status.get("active"):
                raise RuntimeError(status.get("error") or "Diagnostic recorder did not start")
            self._diagnostic_hooks = CalibrationExceptionHooks(self._diagnostic_recorder)
            self._diagnostic_hooks.install()
            self._diagnostic_status.setText(str(path))
            self._update_diagnostics()
        except Exception as exc:
            if self._diagnostic_hooks is not None:
                self._diagnostic_hooks.close()
                self._diagnostic_hooks = None
            self._detach_diagnostics()
            if self._diagnostic_recorder is not None:
                self._diagnostic_recorder.stop()
            self._diagnostic_status.setText(str(exc))
            self._diagnostic_check.blockSignals(True)
            self._diagnostic_check.setChecked(False)
            self._diagnostic_check.blockSignals(False)

    def _update_diagnostics(self) -> None:
        recorder = self._diagnostic_recorder
        if recorder is None or not self._diagnostic_check.isChecked():
            return
        for controller in self._owned_controllers():
            controller._diagnostic_recorder = recorder
        if self._dual_controller is not None:
            self._dual_controller._diagnostic_recorder = recorder
        current = {}
        for controller in self._glove_controllers():
            if controller.connected and controller.backend is not None:
                hand = controller.backend.hand
                current[id(hand)] = hand
                if id(hand) not in self._diagnostic_hands:
                    side = controller.side
                    hand.set_calibration_diagnostic_sink(lambda packet, side=side: recorder.offer(side, packet))
                    self._diagnostic_hands[id(hand)] = hand
                from common.calibration_workflow import step_id
                step = controller.step
                snap = controller.snapshot()
                recorder.set_context(controller.side, {"step": step_id(step.flow, step.trigger),
                    "workflow": getattr(controller.args, "calibration_workflow", "simplified"),
                    "status": snap["status"], "completed": sorted(step_id(controller._steps[i].flow, controller._steps[i].trigger) for i in snap["completed_steps"]),
                    "error": snap["error"]})
        for key, hand in list(self._diagnostic_hands.items()):
            if key not in current:
                hand.set_calibration_diagnostic_sink(None)
        self._diagnostic_hands = current
        status = recorder.status
        self._diagnostic_status.setText(str(status.get("error") or status.get("path") or ""))

    # -- periodic refresh ----------------------------------------------------
    def _on_tick(self) -> None:
        self._promote_pending_gloves()
        self._update_diagnostics()
        for record in self._gloves.values():
            record["controller"].refresh_health()
        if self._pending:
            self._pending[0][0].refresh_health()
        self._sync_mode()
        controller = self._active_controller()
        if self._pending and not self._gloves:
            # Nothing is up yet: show the glove being connected so its
            # handshake status (and any failure) reaches the panel.
            controller = self._pending[0][0]
        hands = (list(controller.hands.values())
                 if isinstance(controller, BimanualCalibrationController) else [controller])
        try:
            for hand in hands:
                hand.begin_guidance_tick()
            controller.auto_capture_tick()
            state = controller.snapshot()
            self._apply_snapshot(state)
            self._apply_preview(state)
        finally:
            for hand in hands:
                hand.end_guidance_tick()

    def _apply_snapshot(self, state: dict) -> None:
        controller = self._active_controller()
        dual = state.get("mode") == "dual"
        self._device_text.setText(state["device_text"])
        firmware_version = state["firmware_version"]
        self._firmware_text.setText(
            L("固件：V{0}", "Firmware: V{0}").format(firmware_version)
            if firmware_version is not None else L("固件：--", "Firmware: --"))
        self._imu_text.setText(state["imu_text"])
        self._fps_text.setText(
            L("流速率：{0:.1f} FPS", "Stream rate: {0:.1f} FPS").format(
                state["stream_fps"])
            if state["connected"] else L("流速率：--", "Stream rate: --"))
        self._motion_text.setText(state["motion_text"])

        steps = controller._steps
        step = steps[state["current_step"]]
        self._step_counter.setText(
            L("步骤 {cur} / {total}", "Step {cur} of {total}").format(
                cur=state["current_step"] + 1, total=len(steps)))
        if dual:
            index = state["current_step"]
            left_step = controller.hands["left"]._steps[index]
            right_step = controller.hands["right"]._steps[index]
            if (left_step.title != right_step.title
                    or left_step.instruction != right_step.instruction):
                self._step_title.setText(
                    L("指根 - 双手向内水平转", "Root - Turn Both Hands Inward"))
                self._instruction.setText(
                    L("左手：", "Left: ") + left_step.instruction + "\n"
                    + L("右手：", "Right: ") + right_step.instruction)
            else:
                self._step_title.setText(step.title)
                self._instruction.setText(step.instruction)
            self._hold.setText(step.hold)
        else:
            self._step_title.setText(step.title)
            self._instruction.setText(step.instruction)
            self._hold.setText(step.hold)
        self._action_btn.setText(
            L("重试当前步骤", "Retry current step") if state["error"]
            else step.action)

        self._status_text.setText(state["status"])
        self._error_text.setText("\n".join(filter(
            None, (state["error"], self._secondary_connection_error))))

        self._progress.setValue(round(state["progress"] * 100))
        self._output_path.setText(state["output"])

        busy = state["busy"]
        connected = state["connected"]
        session = state["session_started"]
        if self._auto_capture_check.isChecked() != state["auto_capture"]:
            blocked = self._auto_capture_check.blockSignals(True)
            self._auto_capture_check.setChecked(state["auto_capture"])
            self._auto_capture_check.blockSignals(blocked)
        self._update_side_badge(controller, dual, connected)
        unlocked = (not self._pending and not busy
                    and not any(c.busy for c in self._owned_controllers()))
        if hasattr(self, "_workflow_combo"):
            self._workflow_combo.setEnabled(unlocked)
            self._return_open_check.setEnabled(unlocked and self._workflow_combo.currentData() == "simplified")
            self._parallel_adduct_check.setEnabled(unlocked)
        self._refresh_btn.setEnabled(not busy)
        self._disconnect_btn.setEnabled(
            not busy and not self._pending and bool(self._gloves))
        # One press connects one glove, so the button stays live until two are
        # up.  It is held while a connect is in flight to keep a double click
        # from opening the same port twice.
        self._connect_btn.setEnabled(
            not busy and not self._pending and len(self._gloves) < 2)
        # The mode only becomes a choice once two gloves are up: with one or
        # none, the firmware sides leave nothing to choose between.
        self._mode_combo.setEnabled(not busy and len(self._gloves) >= 2)
        self._start_btn.setEnabled(not busy and connected)
        self._repair_btn.setEnabled(not busy and connected and session)
        self._recompute_btn.setEnabled(not busy and connected and session)
        self._output_name.setEnabled(not busy)
        self._action_btn.setEnabled(
            not busy and connected and session and not state["auto_capture"]
            and controller.pose_wait_remaining() <= 0.0)
        if hasattr(self, "_pose_wait_label"):
            wait = controller.pose_wait_remaining() if session and not busy else 0.0
            self._pose_wait_label.setText(L(
                "先看清并摆好姿势，{n:.1f} 秒后开始检测。",
                "Review and match the pose; detection starts in {n:.1f}s.").format(n=wait))
            self._pose_wait_label.setVisible(wait > 0.0)
        if hasattr(self, "_skip_btn"):
            is_final = step.trigger == MoCapCalibrateShapeType.VERIFY_OPEN
            self._skip_btn.setVisible(is_final)
            self._skip_btn.setEnabled(is_final and controller._can_skip_current_step())
        self._save_btn.setEnabled(not busy and state["complete"])
        self._done_btn.setEnabled(not busy)

        self._auto_status_label.setText(
            L(*_operation_status(state.get("activity"))) if busy else state["auto_status"])
        self._auto_status_label.setVisible(state["auto_capture"])

        for index, btn in enumerate(self._step_buttons):
            btn.setVisible(index < len(steps))
            if index >= len(steps):
                continue
            title = steps[index].title
            if dual and steps[index].trigger == MoCapCalibrateRootType.YAW:
                title = L("指根 - 双手向内水平转",
                          "Root - Turn Both Hands Inward")
            if index in state.get("skipped_steps", set()):
                marker = L("已跳过", "SKIPPED")
            elif index in state["completed_steps"]:
                marker = L("完成", "DONE")
            elif index == state["current_step"]:
                marker = L("当前", "CURRENT")
            else:
                marker = L("待定", "PENDING")
            btn.setText(f"{index + 1}. [{marker}] {title}")
            btn.setEnabled(not busy and session)

        if dual:
            computing = state.get("activity") == "compute" or controller.hands['left']._is_compute_step(step)
            self._angle_readout.setTextFormat(Qt.RichText)
            self._angle_readout.setText("" if computing else self._dual_angle_html(controller))
            self._angle_readout.setStyleSheet("")
            self._angle_history.setText("")
            self._dual_readiness.setText(self._format_dual_readiness(state))
            self._dual_readiness.show()
        else:
            self._dual_readiness.hide()
            self._angle_readout.setTextFormat(Qt.PlainText)
            angle_snapshot = controller.root_angle_snapshot()
            if angle_snapshot is None:
                self._angle_readout.setText("")
                self._angle_history.setText("")
            else:
                readout, color, history = format_root_angle(angle_snapshot)
                self._angle_readout.setText(readout)
                self._angle_readout.setStyleSheet(
                    f"color: rgb({color[0]},{color[1]},{color[2]});")
                self._angle_history.setText(history)

    def _update_side_badge(self, controller, dual: bool, connected: bool) -> None:
        """Show the hand the firmware names, at the top of the window.

        The ones digit of the firmware patch is the only hand-side marker a
        glove carries (``1.2.91`` left, ``1.2.92`` right); the backend reads it
        as it boots, so this reports what was detected on connect and is never
        something the user sets.  Firmware predating the marker names no hand --
        that is said out loud rather than passed off as a detection, because the
        calibration that follows is only correct for the hand it was run on.
        """
        good, warn, muted = "#4fd08a", "#f0a03c", "#8fa4bd"
        if not connected:
            text, color = L("手型：未连接", "HAND: NOT CONNECTED"), muted
        elif dual:
            unnamed = [side for side in ("left", "right")
                       if getattr(controller.hands[side], "locked_side", None)
                       is None]
            if unnamed:
                text, color = (
                    L("双手：固件未标明手型", "DUAL: FIRMWARE NAMES NO HAND"),
                    warn)
            else:
                text, color = (
                    L("已识别：左手 + 右手", "DETECTED: LEFT + RIGHT"), good)
        elif getattr(controller, "locked_side", None) is not None:
            side_name = (L("左手", "LEFT HAND")
                         if controller.locked_side == "left"
                         else L("右手", "RIGHT HAND"))
            text, color = L(f"已识别：{side_name}",
                            f"DETECTED: {side_name}"), good
        else:
            side_name = (L("左手", "LEFT") if controller.side == "left"
                         else L("右手", "RIGHT"))
            text, color = (
                L(f"固件未标明手型（按{side_name}手标定）",
                  f"FIRMWARE NAMES NO HAND (CALIBRATING AS {side_name})"),
                warn)
        self._side_badge.setText(text)
        # The second literal is *not* an f-string, so a doubled ``}}`` here would
        # survive as two literal braces and leave the rule unbalanced: Qt then
        # refuses the whole stylesheet, and the badge silently loses its colour,
        # border and padding.
        self._side_badge.setStyleSheet(
            f"QLabel {{ color: {color}; border: 1px solid {color}; "
            "border-radius: 4px; padding: 2px 10px; font-weight: 600; }")

    def _format_dual_readiness(self, state: dict) -> str:
        """Two-line readiness readout: one RMS + angle line per hand."""
        step = self._active_controller()._steps[state["current_step"]]
        if state.get("activity") == "compute" or self._controller._is_compute_step(step):
            return L("计算使用已采样本，双手无需保持姿势。",
                     "Computing uses captured samples; neither hand needs to hold a pose.")
        lines = []
        for label, key in (
                (L("左手", "Left hand"), "left"),
                (L("右手", "Right hand"), "right")):
            info = state[key]
            if not info["connected"]:
                lines.append(f"{label}: " + L("未连接", "not connected"))
                continue
            rms_mark = "✓" if info["rms_ok"] else "✗"
            angle_mark = "✓" if info["angle_ok"] else "✗"
            lines.append(
                f"{label}: RMS {info['rms']:.1f}°{rms_mark}  "
                + L("角度", "angle") + angle_mark)
        return "\n".join(lines)

    def _dual_angle_html(self, controller) -> str:
        """Two-line live root-angle readout (rich text): left hand on the
        first line, right hand on the second, each colored by its own verdict
        just like the single-hand readout."""
        muted = _ANGLE_COLORS["muted"]
        lines = []
        for label, side in (
                (L("左手", "Left hand"), "left"),
                (L("右手", "Right hand"), "right")):
            snap = controller.hands[side].root_angle_snapshot()
            if snap is None:
                lines.append(
                    f'<span style="color: rgb({muted[0]},{muted[1]},{muted[2]});">'
                    f"{label} --</span>")
                continue
            readout, color, _history = format_root_angle(snap)
            lines.append(
                f'<span style="color: rgb({color[0]},{color[1]},{color[2]});">'
                f"{label} {readout}</span>")
        return "<br/>".join(lines)

    def _show_named_preview(self, state: dict, filename: str, dual: bool) -> None:
        key = ("named", filename, "dual" if dual else state["side"])
        if key == self._shown_preview_key:
            if state["session_started"] and not state["busy"]:
                self._active_controller().mark_pose_presented()
            return
        try:
            bgr = self._preview.render_named_bgr(filename)
        except (OSError, ValueError, RuntimeError) as exc:
            self._shown_preview_key = None
            self._preview_bgr = None
            self._preview_label.clear()
            self._active_controller().reject_pose_presentation(str(exc))
            return
        self._preview_bgr = bgr
        if not self._set_preview_pixmap():
            return
        self._shown_preview_key = key
        self._preview_caption.setText(L("并指贴合参考 | 四指伸直并拢",
                                        "Adduction reference | straighten and close the four fingers"))
        if state["session_started"] and not state["busy"]:
            self._active_controller().mark_pose_presented()

    def _apply_preview(self, state: dict) -> None:
        preview_index = state["current_step"]
        active = self._active_controller()
        steps = active._steps
        dual = state.get("mode") == "dual"
        computing = (self._controller._is_compute_step(steps[preview_index])
                     or state.get("activity") == "compute")
        # The optional MANO orientation guide augments the same preview timing.
        guides = getattr(self, "_orientation_guides", {})
        if guides:
            root_guide = (steps[preview_index].flow == "root"
                          and not self._controller._is_compute_step(steps[preview_index]))
            self._preview_label.setMinimumHeight(100 if root_guide else 180)
            self._preview_label.setMaximumHeight(120 if root_guide else 300)
            for side, guide in guides.items():
                hand = active.hands[side] if dual else active
                orientation = (hand.root_orientation_snapshot(preview_index)
                               if not computing and (dual or side == state["side"]) else None)
                guide.set_state(side, orientation)
        if computing:
            if self._shown_preview_key != ("compute",):
                self._preview_bgr = None
                self._preview_label.setText("Calculating")
                self._shown_preview_key = ("compute",)
            self._preview_caption.setText(L("使用已采集的标定数据进行计算",
                                            "Computing from captured calibration data"))
            self._compute_hint.setText(L("无需保持手势，可以放松手部。",
                                         "No pose required; you may relax your hands."))
            self._compute_hint.show()
            return
        self._compute_hint.hide()
        shown_step = steps[preview_index]
        if shown_step.preview_path:
            filename = shown_step.preview_path
            if not dual and filename == "dual_parallel_adduct.png":
                filename = f"single_{state['side']}_parallel_adduct.png"
            self._show_named_preview(state, filename, dual)
            return
        if shown_step.trigger == MoCapCalibrateShapeType.VERIFY_OPEN:
            preview_index = 6
        elif shown_step.preview_index is not None:
            preview_index = shown_step.preview_index
        if dual:
            key = ("dual", preview_index)
            if key != self._shown_preview_key:
                try:
                    bgr = self._preview.render_bimanual_bgr(preview_index)
                    self._preview_bgr = bgr
                    if not self._set_preview_pixmap():
                        return
                except (OSError, ValueError, RuntimeError) as exc:
                    self._shown_preview_key = None
                    self._preview_bgr = None
                    self._preview_label.clear()
                    active.reject_pose_presentation(str(exc))
                    return
                self._shown_preview_key = key
                self._preview_caption.setText(
                    L("双手完整手姿势参考 | 左右手分别按 L / R 演示动作",
                      "Dual Full-Hand Reference | Follow the separate L / R poses"))
            if state["session_started"] and not state["busy"]:
                self._active_controller().mark_pose_presented()
            return
        key = (state["side"], preview_index, state["current_step"])
        if key != self._shown_preview_key:
            try:
                bgr = self._preview.render_bgr(state["side"], preview_index)
                self._preview_bgr = bgr  # keep alive for the zero-copy QImage
                if not self._set_preview_pixmap():
                    return
            except (OSError, ValueError, RuntimeError) as exc:
                self._shown_preview_key = None
                self._preview_bgr = None
                self._preview_label.clear()
                active.reject_pose_presentation(str(exc))
                return
            self._shown_preview_key = key
            side_label = L("左", "LEFT") if state["side"] == "left" else L("右", "RIGHT")
            self._preview_caption.setText(
                L("固定完整手势参考 | {side} | 步骤 {n}",
                  "Fixed Full-Hand Reference | {side} | STEP {n}").format(
                      side=side_label, n=state["current_step"] + 1))
        if state["session_started"] and not state["busy"]:
            self._active_controller().mark_pose_presented()

    def _set_preview_pixmap(self) -> bool:
        """Fit the generated reference image into the preview area.

        Keeping the source BGR array on ``self`` avoids a dangling QImage
        buffer, while scaling the resulting pixmap on every resize prevents a
        fixed 660px preview from forcing the whole calibration window wide.
        """
        bgr = self._preview_bgr
        if bgr is None or self._preview_label.size().isEmpty():
            return False
        height, width = bgr.shape[:2]
        image = QImage(
            bgr.data, width, height, bgr.strides[0],
            QImage.Format.Format_BGR888)
        pixmap = QPixmap.fromImage(image)
        self._preview_label.setPixmap(pixmap.scaled(
            self._preview_label.size(), Qt.KeepAspectRatio,
            Qt.SmoothTransformation))
        return True

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._set_preview_pixmap()

    def closeEvent(self, ev) -> None:  # noqa: N802
        # Do not detach/shut down devices while a calibration worker can still
        # publish a result. Keep Qt responsive while the owned workers settle.
        controllers = self._owned_controllers()
        pair = self._dual_controller
        if any(c.busy for c in controllers) or (pair is not None and pair._busy):
            for controller in controllers:
                controller.auto_capture = False
            if pair is not None:
                pair.auto_capture = False
            self.setEnabled(False)
            ev.ignore()
            if not getattr(self, "_close_wait_scheduled", False):
                self._close_wait_scheduled = True
                def retry_close():
                    self._close_wait_scheduled = False
                    self.close()
                QTimer.singleShot(100, retry_close)
            return
        # Stop the 120 ms tick first.  Closing a window does not delete it --
        # the timer's connection to ``_on_tick`` keeps it alive -- and the
        # launcher goes straight back to the live viewer's event loop, so an
        # unstopped timer would keep ticking a window nobody can see any more.
        self._timer.stop()
        self._detach_diagnostics()
        # Whoever holds the hands shuts them down, so give the pair back first:
        # one holder, one shutdown.  Shutting the coordinator down in place
        # would instead empty its ``hands`` while leaving itself referenced and
        # ``_dual_mode`` True, and every later tick would index ``hands["left"]``
        # of a coordinator that owns nothing (the reported ``KeyError: 'left'``).
        try:
            self._drop_dual_pair()
            for controller in self._owned_controllers():
                controller.shutdown()
        except BaseException as exc:
            _record_calibration_failure(self._controller, "shutdown", str(exc), sys.exc_info())
            raise
        finally:
            if getattr(self, "_diagnostic_hooks", None) is not None:
                self._diagnostic_hooks.close()
                self._diagnostic_hooks = None
            if self._diagnostic_recorder is not None:
                self._diagnostic_recorder.stop()
        ev.accept()


def run_calibration_session(args) -> int | str:
    """Run one calibration session.

    Returns ``"done"`` when the user pressed Calibration Complete (the launcher
    then switches back to the live viewer), otherwise the Qt event-loop exit
    code (an int).
    """
    set_lang(args.lang)
    controller = CalibrationController(args)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    window = CalibrationWindow(controller, args)
    window.show()
    exit_code = app.exec()
    if window._finished:
        return "done"
    return exit_code


def run_gui(args) -> int:
    """Standalone entry point: run a session and map ``"done"`` to exit code 0."""
    result = run_calibration_session(args)
    return 0 if result == "done" else result


def main(argv=None) -> int:
    print(f"Host software v{APP_VERSION}, SDK v{get_version()}: "
          f"HAND2mm 16-IMU calibration")
    return run_gui(_parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
