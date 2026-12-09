"""Fixed local HAND2mm runtime backend selection."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def load_runtime_backend(path: Path | None = None) -> dict[str, Any]:
    """Return the fixed local runtime backend.

    HAND2mm 本地运行时(hand_pinky_plus_2mm)现在是唯一后端：
    原先的 ``local_runtime_override.json``(项目根目录 + ``algorithm/resources``)
    已随 SDK 清理合并写死在这里，两个 JSON 已删除。
    ``path`` 参数仅为兼容旧调用方保留，实际被忽略。
    """
    return {
        "schema": "stm32-imu-usb-local-runtime-override",
        "schema_version": 1,
        "local_only": True,
        "backend": "hand_pinky_plus_2mm",
        "pinky_extra_length_mm": 2.0,
    }


def create_runtime_solver(hand_config, side: str, geometry_path):
    """16 IMU -> HAND(MANO) -> 21 关节点的唯一本地求解后端。

    ``geometry_path`` 仅为兼容旧调用方保留：MANO 路径使用 ``assets/hand`` 的
    手模型，不读取手部几何 JSON。
    """
    from algorithm.glove_21_live_lite import Glove21SolverLite
    backend = load_runtime_backend()
    solver = Glove21SolverLite(hand_config, side)
    backend["pose_postprocess"] = (
        "sensor-motion-refit-v1" if solver.sensor_motion_refit is not None
        else "gesture-retarget-v1" if solver.gesture_retarget is not None
        else "legacy-contact")
    return solver, backend


def backend_metadata(backend: dict[str, Any], geometry_path) -> dict[str, Any]:
    """会话元数据用的后端描述（唯一后端 hand_pinky_plus_2mm）。"""
    return {
        "type": "hand_pinky_plus_2mm",
        "local_only": True,
        "pinky_extra_length_mm": 2.0,
        "hand_model_required": True,
    }
