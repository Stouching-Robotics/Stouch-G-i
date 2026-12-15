"""Public offline 16-IMU to HAND2mm 21-keypoint solver."""

from __future__ import annotations

import copy
from pathlib import Path
from threading import RLock

import numpy as np

import sdk
from algorithm.solver import HandSolverEngine as _Engine
from common.types import KeypointFrame, RawImuFrame, SolvedHandFrame


class HandSolver:
    __slots__ = ("_impl", "_stream_lock", "_connection")

    def __init__(self, side: str, calibration: Path | str,
                 geometry: Path | str | None = None):
        fist_diagnostics = getattr(sdk, "_MANO_FIST_DIAGNOSTICS", False)
        if geometry is None:
            self._impl = _Engine(side, calibration, fist_diagnostics=fist_diagnostics)
        else:
            self._impl = _Engine(side, calibration, geometry, fist_diagnostics=fist_diagnostics)
        self._stream_lock = RLock()
        self._connection = (None, None)

    @property
    def side(self) -> str:
        return self._impl.side

    def neutral_joints(self) -> np.ndarray:
        with self._stream_lock:
            return self._impl.neutral_joints()

    def set_root_limits_enabled(self, enabled: bool) -> None:
        """Enable four-finger twist/spread and flexion limits (default False)."""
        self._impl.set_root_limits_enabled(enabled)

    def set_root_limits_blending_enabled(self, enabled: bool) -> None:
        """Relax joint limits linearly toward opposition (default True)."""
        self._impl.set_root_limits_blending_enabled(enabled)

    def set_fist_correction_enabled(self, enabled: bool) -> None:
        """Correct the four fingers near the sampled fist; preserve independent thumb motion."""
        self._impl.set_fist_correction_enabled(enabled)

    def set_parallel_adduct_enabled(self, enabled: bool) -> None:
        """Add the calibrated together-finger spread offset on the four MCP joints."""
        self._impl.set_parallel_adduct_enabled(enabled)

    def set_contact_controls(self, enabled: bool, blend: float = 1.0) -> None:
        """Control original runtime attraction (including solved recordings)."""
        self._impl.set_contact_controls(enabled, blend)

    @property
    def pose_recording_metadata(self) -> dict:
        """Snapshot the selected solver mode/profile for replay provenance."""
        shape = self._impl.hand_config.param_shape_calib
        shape = shape if isinstance(shape, dict) else {}
        return {
            "pose_postprocess": self.backend.get("pose_postprocess", "legacy-contact"),
            "gesture_profile": copy.deepcopy(shape.get("gesture_retarget")),
            "motion_refit_profile": copy.deepcopy(shape.get("sensor_motion_refit")),
        }

    @property
    def neutral_imu_xyzw(self) -> np.ndarray:
        """Return the calibrated neutral 16-IMU quaternion array."""

        return self._impl.neutral_imu_xyzw

    @property
    def backend(self) -> dict:
        """Return non-secret runtime identification for UI/session metadata."""

        return dict(self._impl.backend)

    def solve(self, imu_xyzw: np.ndarray,
              valid_mask: np.ndarray | None = None) -> SolvedHandFrame:
        """Solve logical, axis-corrected IMUs in reference sensor order.

        In the development SDK, status details carry ``fist_max_error_mm``,
        the maximum wrist-local fingertip error before display corrections.
        """
        with self._stream_lock:
            return self._impl.solve(imu_xyzw, valid_mask)

    def process(self, frame: RawImuFrame) -> KeypointFrame:
        """Solve one physical IMU frame into 21 wrist-relative keypoints in metres.

        The development fist error is ``None`` during warmup or when this
        packet lacks an accepted observation for any IMU.
        """

        with self._stream_lock:
            connection = (getattr(frame, "_stream_id", None),
                          getattr(frame, "connection_generation", None))
            if connection != self._connection:
                self._impl.reset_stream_state()
                self._connection = connection
            return self._impl.process(frame)

    solve_raw = process

    def reset_stream_state(self) -> None:
        """Clear temporal state before changing to another acquisition session."""
        with self._stream_lock:
            self._impl.reset_stream_state()
            self._connection = (None, None)

    @property
    def mesh_vertices_m(self) -> np.ndarray | None:
        """The newest wrist-relative MANO mesh in metres, or None before a solve."""
        with self._stream_lock:
            for candidate in (self._impl, getattr(self._impl, "_solver", None)):
                vertices = getattr(candidate, "last_mesh_vertices_m", None)
                if vertices is None:
                    continue
                value = np.asarray(vertices, dtype=np.float32)
                if value.shape == (778, 3) and np.isfinite(value).all():
                    return value.copy()
        return None


def open_pose_processor(side: str, calibration: Path | str) -> HandSolver:
    """Load a HAND2mm calibration for offline or live IMU pose processing."""
    return HandSolver(side, Path(calibration).expanduser())
