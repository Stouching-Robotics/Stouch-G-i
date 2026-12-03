"""Pressure-only acquisition over one SDK glove transport per hand."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Event, Lock, RLock, Thread
import time

import numpy as np

from common.errors import DeviceBindingError, StreamClosedError, StreamTimeoutError
from common.types import _side
from sdk.force import ForceCalibrationResult, _ForceCalibrationSession, _force_for_scan
from sdk.transport import (
    _RawLinkConfig, _make_resolved_raw_stream, _normalise_kind, check_frame_side,
)


@dataclass(frozen=True)
class PressureFrame:
    side: str
    sequence: int
    timestamp_us: int
    tactile_adc: np.ndarray
    force_n: np.ndarray | None
    force_source: str
    force_status: str
    force_error: str
    connection_id: str
    baseline_id: str | None
    firmware_version: str
    link_kind: str
    port: str
    tactile_fresh: bool

    @property
    def force_fresh(self) -> bool:
        return self.tactile_fresh and self.force_n is not None


class _PressureLinkConfig(_RawLinkConfig):
    include_tactile = True


class PressureMonitor(_ForceCalibrationSession):
    """Use start/read/close on a worker; latest is a non-waiting snapshot.

    Select a port, a serial number, or a registered hand binding. Coefficients
    are loaded on this same port independently of pressure frame delivery.
    """

    def __init__(self, side, *, port=None, link="auto", serial_number=None, registry=None):
        self.config = _PressureLinkConfig(_side(side), _normalise_kind(link),
                                          serial_number, registry)
        self._requested_port = None if port is None else str(port).strip()
        if self._requested_port == "":
            raise ValueError("port must not be empty")
        self._lifecycle_lock = Lock()
        self._lock = RLock()
        self._stop = Event()
        self._started = False
        self._stream = None
        self._tactile = None
        self._link = None
        self._last_scan = None
        self._parameter_worker = None
        self._probed_connection_id = None
        self._init_force_state()

    @property
    def side(self) -> str:
        return self.config.side

    @property
    def connected(self) -> bool:
        with self._lock:
            return (self._started and self._stream.connected
                    and not self._stream._transport.stop_event.is_set())

    @property
    def port(self) -> str | None:
        with self._lock:
            if self._stream is not None:
                return self._stream.port or self._link.port
            return None

    @property
    def status(self) -> str:
        with self._lock:
            return self._stream.status if self._started else "closed"

    def start(self) -> PressureMonitor:
        with self._lifecycle_lock:
            if self._started:
                return self
            if self._stream is not None:
                self._close_stream()
            link, stream = _make_resolved_raw_stream(
                self.config, self._requested_port, probe_firmware=False)
            with self._lock:
                self._stop = Event()
                self._link = link
                self._stream = stream
                self._tactile = stream.tactile_stream()
                self._invalidate_force()
            try:
                stream.start()
            except BaseException:
                self._close_stream()
                raise
            with self._lock:
                self._started = True
        return self

    def _close_stream(self) -> None:
        with self._lock, self._transport_state_lock():
            self._started = False
            self._stop.set()
            self._last_scan = None
            self._probed_connection_id = None
            self._sync_force_connection()
            stream = self._stream
            parameter_worker = self._parameter_worker

        if stream is not None:
            stream.stop()
        if parameter_worker is not None:
            parameter_worker.join(timeout=3.0)
            if parameter_worker.is_alive():
                raise StreamClosedError("pressure parameter worker did not stop")
        with self._lock:
            self._stream = self._tactile = self._link = self._parameter_worker = None

    def close(self) -> None:
        """Stop this monitor or raise while ownership is retained for a retry."""
        with self._lifecycle_lock:
            self._close_stream()

    def __enter__(self) -> PressureMonitor:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()

    def _check_side(self, firmware: str | None) -> None:
        check_frame_side(self.side, self._link, firmware)

    def _read_parameters(self, timeout_s, *, connection_id=None) -> ForceCalibrationResult:
        try:
            return self._read_force_calibration(
                timeout_s, expected_connection_id=connection_id, validate_side=self._check_side)
        except DeviceBindingError as exc:
            return ForceCalibrationResult(False, error=str(exc), status="invalid")

    def read_force_calibration(self, *, timeout_s=5.0) -> ForceCalibrationResult:
        """Read parameters explicitly on the pressure port; call from a worker."""
        return self._read_parameters(timeout_s)

    def _start_parameter_read(self, connection_id: str) -> None:
        if (self._has_legacy_force_reference()
                or self._force_state["source"] != "unavailable"
                or self._probed_connection_id == connection_id
                or (self._parameter_worker is not None and self._parameter_worker.is_alive())):
            return
        self._probed_connection_id = connection_id
        self._parameter_worker = Thread(
            target=self._read_parameters, kwargs={"timeout_s": 5.0, "connection_id": connection_id},
            name=f"PressureParameters-{self.side}", daemon=True)
        self._parameter_worker.start()

    def _make_frame(self, sample, firmware: str, *, fresh: bool) -> PressureFrame:
        state = self._force_snapshot()
        adc = sample.samples.copy()
        force, status, error = _force_for_scan(adc, self.side, state, self._force_baseline)
        return PressureFrame(
            side=self.side, sequence=sample.sequence, timestamp_us=sample.timestamp_us,
            tactile_adc=adc, force_n=force, force_source=state["source"],
            force_status=status, force_error=error, connection_id=state["connection_id"],
            baseline_id=state["baseline_id"], firmware_version=firmware,
            link_kind=self._link.kind, port=self._stream.port or self._link.port,
            tactile_fresh=fresh)

    def read(self, timeout: float | None = 0.25) -> PressureFrame:
        """Return the newest unread valid pressure scan for the current connection."""
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        with self._lock:
            stream, stop = self._stream, self._stop

        while True:
            with self._lock, self._transport_state_lock():
                if not self._started or self._stream is not stream:
                    raise StreamClosedError("pressure monitor is closed")
                transport = stream._transport
                if transport.stop_event.is_set():
                    raise StreamClosedError(stream.status)
                self._sync_force_connection()
                connection_id = self._force_connection_id
                if connection_id is not None:
                    generation = transport.connection_generation
                    for sample in reversed(self._tactile.poll()):
                        if getattr(sample, "_connection_generation", None) == generation:
                            firmware = sample._wire_firmware_version
                            self._check_side(firmware)
                            self._last_scan = (connection_id, sample, firmware)
                            self._start_parameter_read(connection_id)
                            return self._make_frame(sample, firmware, fresh=True)

            wait = 0.01 if deadline is None else min(0.01, deadline - time.monotonic())
            if wait <= 0:
                raise StreamTimeoutError("timed out waiting for a pressure frame")
            stop.wait(wait)

    def latest(self) -> PressureFrame | None:
        """Return the last consumed scan if it belongs to the live connection."""
        with self._lock, self._transport_state_lock():
            self._sync_force_connection()
            if (self._last_scan is None or not self._started
                    or self._stream._transport.stop_event.is_set()):
                return None
            connection_id, sample, firmware = self._last_scan
            if connection_id != self._force_connection_id:
                return None
            return self._make_frame(sample, firmware, fresh=False)
