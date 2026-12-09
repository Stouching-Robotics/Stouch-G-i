"""Plaintext repeated single-glove Parquet recording implementation."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import copy

from glove_io.recording import (
    KeypointParquetRecorderWithIMU, SkeletonRenderer, make_hand_result)
from glove_io.session import (
    load_session_metadata, release_recording_path, reserve_recording_path,
    session_metadata_path, update_session_metadata, write_session_metadata)
from common.paths import APP_ROOT as SDK_ROOT
from common.types import (
    GloveConfig, HandFrame, RecordingResult, RecordingStatus)


class SingleRecordingSession:
    def __init__(self, config: GloveConfig, serial_number: str = "", *,
                 pose_metadata: dict | None = None):
        self.config = config
        self.pose_metadata = copy.deepcopy(pose_metadata or {})
        default_root = SDK_ROOT / (
            "data/keypoints_21_left"
            if config.side == "left" else "data/keypoints_21")
        self.output_root = Path(config.recording_root or default_root)
        self.serial_number = str(serial_number or "")
        self.projector = SkeletonRenderer()
        self.base_output_path: Path | None = None
        self.output_path: Path | None = None
        self.recorder: KeypointParquetRecorderWithIMU | None = None
        self.state = "idle"
        self.take_index = 0
        self.started_s: float | None = None
        self.metadata_written = False

    @property
    def frame_count(self) -> int:
        return self.recorder.frame_count if self.recorder is not None else 0

    def _new_base_path(self, name: str | None) -> Path:
        session_name = str(name or datetime.now().strftime("%Y%m%d_%H%M%S"))
        if not session_name or "/" in session_name or "\\" in session_name:
            raise ValueError("recording name must not contain a path")
        return self.output_root / session_name / "chunk-000.parquet"

    def start(self, name: str | None = None) -> RecordingStatus:
        if self.state not in {"idle", "saved"}:
            raise RuntimeError(f"cannot start recording from state {self.state}")
        if self.base_output_path is None or name is not None:
            self.base_output_path = self._new_base_path(name)
            if name is not None and self.state == "saved":
                self.take_index = 0
        take_index = self.take_index + 1
        output_path = reserve_recording_path(self.base_output_path, take_index)
        try:
            recorder = KeypointParquetRecorderWithIMU(
                output_path, checkpoint_frames=600, side=self.config.side,
                usb_serial=self.serial_number)
        except Exception:
            release_recording_path(output_path)
            raise
        self.take_index = take_index
        self.output_path = output_path
        self.recorder = recorder
        self.started_s = None
        self.metadata_written = False
        self.state = "recording"
        return self.status()

    def _metadata(self) -> dict:
        return {
            "mode": "single",
            "side": self.config.side,
            "sides": [self.config.side],
            "sample_fps": float(self.config.sample_rate_hz),
            "devices": {
                self.config.side: {"usb_serial": self.serial_number},
            },
            "calibration_files": {
                self.config.side: str(Path(
                    self.config.calibration).resolve()),
            },
            "recording": {"take_index": self.take_index},
            "kinematics": {"pose_postprocess_by_side": {
                self.config.side: self.pose_metadata.get('pose_postprocess', 'legacy-contact')}},
            "gesture_profiles": ({self.config.side: copy.deepcopy(self.pose_metadata['gesture_profile'])}
                                 if self.pose_metadata.get('gesture_profile') is not None else {}),
            "motion_refit_profiles": ({self.config.side: copy.deepcopy(self.pose_metadata['motion_refit_profile'])}
                                      if self.pose_metadata.get('motion_refit_profile') is not None else {}),
        }

    def add(self, frame: HandFrame) -> bool:
        if self.state != "recording" or self.recorder is None:
            return False
        assert self.output_path is not None
        frame_s = float(frame.timestamp_us) / 1_000_000.0
        if self.started_s is None:
            self.started_s = frame_s
        if not self.metadata_written:
            write_session_metadata(self.output_path, self._metadata())
            self.metadata_written = True
        timestamp_s = max(0.0, frame_s - self.started_s)
        uv, _ = self.projector.project(frame.joints_smoothed_m)
        result = make_hand_result(
            frame.side,
            frame.joints_raw_m,
            frame.joints_smoothed_m,
            uv,
            imu_ready=bool(frame.imu_valid.all()),
        )
        self.recorder.add(
            self.frame_count,
            timestamp_s,
            result,
            imu_quats=frame.imu_xyzw,
            # The processed pressure column is left to the caller: the SDK
            # delivers raw ADC only, so this path records ``tactile_raw``
            # below and writes NaN into the processed column, which is what a
            # consumer without its own preprocessor should see.
            tactile=None,
            raw_imu_quats=frame.raw_imu_xyzw,
            raw_present_mask=frame.raw_imu_present,
            raw_valid_mask=frame.raw_imu_valid,
            raw_device_timestamp_us=frame.raw_device_timestamp_us,
            tactile_raw=frame.tactile_raw,
        )
        return True

    def stop(self) -> RecordingResult:
        if self.state != "recording" or self.recorder is None:
            raise RuntimeError("recording has not been started")
        path = self.recorder.save()
        if path is not None:
            frame_count = self.frame_count
            duration_s = self.recorder.duration_s
            sample_fps = (
                (frame_count - 1) / duration_s
                if frame_count >= 2 and duration_s > 0.0
                else float(self.config.sample_rate_hz))
            update_session_metadata(path, {
                "sample_fps": sample_fps,
                "recording": {
                    "frame_count": frame_count,
                    "duration_s": duration_s,
                },
            })
            metadata = load_session_metadata(path)
        else:
            metadata = {}
        release_recording_path(self.recorder.output_path)
        self.state = "saved"
        recording = metadata.get("recording", {})
        return RecordingResult(
            parquet_path=path,
            session_path=(session_metadata_path(path)
                          if path is not None else None),
            take_index=self.take_index,
            frame_count=int(recording.get("frame_count", 0)),
            duration_s=float(recording.get("duration_s", 0.0)),
            sample_fps=float(metadata.get(
                "sample_fps", self.config.sample_rate_hz)),
        )

    def status(self) -> RecordingStatus:
        return RecordingStatus(
            state=self.state,
            take_index=self.take_index,
            frame_count=self.frame_count,
            output_path=self.output_path,
        )
