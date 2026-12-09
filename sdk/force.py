"""Per-region linear conversion from raw tactile ADC samples to finger force.

The five 2026-09 pressure-response reports define three regions per finger
using ``response_ADC = k * force_N + b``.  The glove's 12-bit raw ADC is
midscale-biased and the reports fit the 0..2047 response span. Device v4
profiles use a measured per-cell unloaded baseline before applying their
unchanged inverse relation. The older pure helper retains its fixed zero.

This is the SDK's standalone copy of :mod:`gui.pressure_linear_fit`, so a
customer can convert ``HandFrame.tactile_raw`` to newtons without importing the
viewer tree (which pulls in cv2).  The region routing table below is physically
identical to ``gui.rendering.tactile.HAND_REGIONS_LEFT/RIGHT``; if the physical
wiring ever changes, update both places.
"""

from __future__ import annotations

import copy
from contextlib import nullcontext
from dataclasses import dataclass
import threading
import time
from uuid import uuid4

import numpy as np

from common.errors import StreamClosedError

from sdk.force_codec import decode_force_parameters


# Exact STPF v4 block read from the reference glove after flashing.
_LEGACY_FORCE_REFERENCE_DATA = bytes.fromhex(
    "535450460400060100b5050501014003870102950329010321052201047d03510105cb082002"
)
_LEGACY_FORCE_REFERENCE = decode_force_parameters(_LEGACY_FORCE_REFERENCE_DATA)


def _uses_legacy_force_reference(firmware: str | None, side: str) -> bool:
    # The wire parser emits canonical dotted-decimal strings. Only 2.0.6
    # and its matching hand-side encoding are eligible.
    return isinstance(firmware, str) and (
        firmware == "2.0.6"
        or firmware == {"left": "2.0.61", "right": "2.0.62"}.get(side)
    )


FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
MATRIX_ROWS = 16
MATRIX_COLS = 16

# Firmware ADC scale: 0 pressure is at the 12-bit midpoint, and the response
# used by the PDF reports occupies the positive half of the range.  This is a
# fixed wire/data-format conversion, not the per-session baseline feature.
RAW_ADC_ZERO = 2048.0
RAW_ADC_RESPONSE_MAX = 2047.0
_REFERENCE_FORCE_BASELINE = np.full((MATRIX_ROWS, MATRIX_COLS), RAW_ADC_ZERO, dtype=np.float32)
_REFERENCE_FORCE_BASELINE.setflags(write=False)

# Report order: thumb, index, middle, ring, pinky; three tested regions each.
LINEAR_K = np.asarray([
    (312.9, 313.1, 317.7),
    (723.4, 726.2, 711.9),
    (725.2, 724.2, 708.5),
    (429.5, 431.6, 444.2),
    (258.9, 259.6, 254.7),
], dtype=np.float32)
LINEAR_B = np.asarray([
    (511.4, 505.8, 480.0),
    (463.7, 461.3, 475.5),
    (410.3, 410.3, 430.2),
    (432.6, 447.6, 442.3),
    (389.8, 373.0, 386.2),
], dtype=np.float32)

# Routing table: which 16x16 matrix cells belong to each finger/palm region.
# Right hand: fingers form a vertical band in columns 12-15 stacked along rows
# (thumb 1-3 / index 4-6 / middle 7-9 / ring 10-12 / pinky 13-15), palm is
# rows 1-15 x cols 3-11.  Left hand: fingers form a horizontal band in rows
# 0-3 (pinky 0-2 / ring 3-5 / middle 6-8 / index 9-11 / thumb 12-14), palm is
# rows 4-12 x cols 0-14.  Mirrors gui.rendering.tactile exactly.
PRESSURE_REGIONS_RIGHT = {
    "thumb": {"name": "Thumb", "rows": [1, 2, 3], "cols": [15, 14, 13, 12]},
    "index": {"name": "Index", "rows": [4, 5, 6], "cols": [15, 14, 13, 12]},
    "middle": {"name": "Middle", "rows": [7, 8, 9], "cols": [15, 14, 13, 12]},
    "ring": {"name": "Ring", "rows": [10, 11, 12], "cols": [15, 14, 13, 12]},
    "pinky": {"name": "Pinky", "rows": [13, 14, 15], "cols": [15, 14, 13, 12]},
    "palm": {"name": "Palm", "rows": list(range(1, 16)), "cols": list(range(11, 2, -1))},
}
PRESSURE_REGIONS_LEFT = {
    "thumb": {"name": "Thumb", "rows": [3, 2, 1, 0], "cols": [12, 13, 14]},
    "index": {"name": "Index", "rows": [3, 2, 1, 0], "cols": [9, 10, 11]},
    "middle": {"name": "Middle", "rows": [3, 2, 1, 0], "cols": [6, 7, 8]},
    "ring": {"name": "Ring", "rows": [3, 2, 1, 0], "cols": [3, 4, 5]},
    "pinky": {"name": "Pinky", "rows": [3, 2, 1, 0], "cols": [0, 1, 2]},
    "palm": {
        "name": "Palm",
        "rows": list(range(12, 3, -1)),
        "cols": list(range(14, -1, -1)),
    },
}


def _force_from_response(response_adc: np.ndarray, k: float, b: float) -> np.ndarray:
    """Apply one stored ``ADC = k * force + b`` pair (normalized scale)."""

    slope = float(k) * RAW_ADC_RESPONSE_MAX
    intercept = float(b) * RAW_ADC_RESPONSE_MAX
    if not np.isfinite(slope) or not np.isfinite(intercept) or slope <= 0.0:
        return np.full_like(response_adc, np.nan, dtype=np.float32)
    return np.maximum(0.0, (response_adc - intercept) / slope)


def _compact_pair_sets(calibration: dict) -> dict[int, list[tuple[float, float]]]:
    """Extract the plain-data compact block returned by the firmware reader."""

    result: dict[int, list[tuple[float, float]]] = {}
    for item in calibration.get("sets") or []:
        try:
            set_index = int(item["set_index"])
            regions = [
                (float(region["k"]), float(region["b"]))
                for region in item.get("regions") or []
            ]
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= set_index < 6 and regions:
            result[set_index] = regions
    return result


def _fit_from_compact_block(
        adc: np.ndarray, side: str, calibration: dict) -> np.ndarray:
    """Convert a compact six-set firmware block into a 16x16 force matrix."""

    regions = PRESSURE_REGIONS_LEFT if side == "left" else PRESSURE_REGIONS_RIGHT
    pairs = _compact_pair_sets(calibration)
    force = np.full((MATRIX_ROWS, MATRIX_COLS), np.nan, dtype=np.float32)

    def apply_region(rows, columns, pair) -> None:
        row_index = np.asarray(list(rows), dtype=np.intp)
        column_index = np.asarray(list(columns), dtype=np.intp)
        if row_index.size == 0 or column_index.size == 0:
            return
        values = adc[np.ix_(row_index, column_index)]
        force[np.ix_(row_index, column_index)] = _force_from_response(
            values, pair[0], pair[1])

    def apply_set(set_index: int, name: str) -> None:
        set_pairs = pairs.get(set_index)
        if not set_pairs:
            return
        config = regions[name]
        rows = list(config["rows"])
        columns = list(config["cols"])
        if len(set_pairs) == 1:
            apply_region(rows, columns, set_pairs[0])
        elif len(set_pairs) == 3:
            if name == "palm":
                row_groups = np.array_split(np.asarray(rows, dtype=np.intp), 3)
                for group, pair in zip(row_groups, set_pairs):
                    apply_region(group.tolist(), columns, pair)
            elif len(rows) == 3:
                for row, pair in zip(rows, set_pairs):
                    apply_region([row], columns, pair)
            elif len(columns) == 3:
                for column, pair in zip(columns, set_pairs):
                    apply_region(rows, [column], pair)

    for set_index, name in enumerate(
            ("thumb", "index", "middle", "ring", "pinky", "palm")):
        apply_set(set_index, name)
    return force


def fit_finger_force_matrix(
        adc_matrix: np.ndarray, side: str,
        calibration: dict | None = None, *, baseline=None) -> np.ndarray:
    """Fit raw ADC samples to force (newtons); uncalibrated cells are NaN.

    ``adc_matrix`` is the original 0..4095 ``HandFrame.tactile_raw`` matrix,
    irrespective of whether a viewer's optional baseline-subtracted pressure
    display is on.

    ``side`` is ``"left"`` or ``"right"`` (``HandFrame.side``).

    A v4 delta-ADC calibration requires a finite 16x16 measured ``baseline``.
    Its response is clip(raw - baseline, 0, 2047); stored k/b are unchanged.

    A legacy ``calibration`` is the compact decoded block
    returned by the calibration tooling's compact-block reader (a dict with a
    ``"sets"`` list of ``{"set_index", "regions": [{"k", "b"}, ...]}``).  The
    stored k/b pairs then replace the built-in report constants; they are
    fitted against the raw ADC column, so the 2048 zero level is not subtracted
    again.
    """

    adc = np.asarray(adc_matrix, dtype=np.float32)
    if adc.shape != (16, 16):
        raise ValueError(f"pressure matrix must be 16x16, got {adc.shape}")
    hand = str(side).lower()
    if hand not in {"left", "right"}:
        raise ValueError("side must be 'left' or 'right'")
    if calibration is not None:
        model = calibration.get("model")
        if model == "delta_adc":
            from sdk.force_codec import REGION_KEYS, ForceParameterError
            fits = calibration.get("fits")
            if calibration.get("version") != 4 or not isinstance(fits, dict) or set(fits) != set(REGION_KEYS) or "sets" in calibration:
                raise ForceParameterError("invalid delta calibration schema")
            if baseline is None:
                raise ValueError("v4 force requires a measured baseline")
            measured = np.asarray(baseline, dtype=np.float32)
            if measured.shape != (16, 16) or not np.all(np.isfinite(measured)):
                raise ValueError("baseline must be a finite 16x16 matrix")
            response = np.where(np.isfinite(adc), np.clip(
                adc - measured, 0.0, RAW_ADC_RESPONSE_MAX), np.nan)
            force = np.full((16, 16), np.nan, dtype=np.float32)
            regions = PRESSURE_REGIONS_LEFT if hand == "left" else PRESSURE_REGIONS_RIGHT
            for key, name in zip(REGION_KEYS, (*FINGER_NAMES, "palm")):
                if any(isinstance(fits[key][coefficient], bool) for coefficient in ("k", "b")):
                    raise ForceParameterError("invalid boolean coefficient")
                k, b = float(fits[key]["k"]), float(fits[key]["b"])
                if not np.isfinite(k) or k <= 0 or not np.isfinite(b):
                    raise ForceParameterError("invalid coefficient")
                idx = np.ix_(regions[name]["rows"], regions[name]["cols"])
                force[idx] = np.maximum(0.0, (response[idx] - b) / k)
            return force
        if model not in (None, "raw_adc_normalized") or "fits" in calibration:
            raise ValueError("conflicting calibration schema")
        return _fit_from_compact_block(adc, hand, calibration)

    response_adc = np.clip(
        adc - RAW_ADC_ZERO, 0.0, RAW_ADC_RESPONSE_MAX)

    regions = PRESSURE_REGIONS_LEFT if hand == "left" else PRESSURE_REGIONS_RIGHT
    force = np.full((16, 16), np.nan, dtype=np.float32)
    for finger, name in enumerate(FINGER_NAMES):
        config = regions[name]
        rows = list(config["rows"])
        columns = list(config["cols"])
        if len(rows) == 3:
            for region, row in enumerate(rows):
                force[row, columns] = np.maximum(
                    0.0,
                    (response_adc[row, columns] - LINEAR_B[finger, region])
                    / LINEAR_K[finger, region],
                )
        elif len(columns) == 3:
            for region, column in enumerate(columns):
                force[rows, column] = np.maximum(
                    0.0,
                    (response_adc[rows, column] - LINEAR_B[finger, region])
                    / LINEAR_K[finger, region],
                )
        else:
            raise ValueError(
                f"{hand} {name} must expose exactly three fitted regions")
    return force


__all__ = [
    "FINGER_NAMES",
    "LINEAR_B",
    "LINEAR_K",
    "PRESSURE_REGIONS_LEFT",
    "PRESSURE_REGIONS_RIGHT",
    "RAW_ADC_RESPONSE_MAX",
    "RAW_ADC_ZERO",
    "fit_finger_force_matrix",
]


def _force_for_scan(tactile_raw, side, force_state, baseline):
    force = None
    force_status = force_state["status"]
    force_error = force_state["error"]
    if force_state["calibration"] is not None:
        if baseline is None and force_state["source"] == "reference":
            baseline = _REFERENCE_FORCE_BASELINE
        if force_state["calibration"]["model"] == "delta_adc" and baseline is None:
            force_status = "no_baseline"
            force_error = "measured force baseline is unavailable"
        elif tactile_raw is None:
            force_status = "no_tactile"
        else:
            force = fit_finger_force_matrix(
                tactile_raw, side, force_state["calibration"], baseline=baseline)
    return force, force_status, force_error


@dataclass(frozen=True)
class ForceCalibrationResult:
    ok: bool
    calibration: dict | None = None
    data: bytes | None = None
    error: str = ""
    status: str = "unread"


class _ForceCalibrationSession:
    """Connection-scoped force parameters for pose and tactile acquisition."""

    def _init_force_state(self):
        self._force_revision = 0
        self._force_session_id = uuid4().hex
        self._force_connection_key = None
        self._force_connection_id = None
        self._force_baseline = None
        self._force_baseline_id = None
        self._force_baseline_revision = 0
        self._force_generation = None
        self._force_device_data = None
        self._force_read_lock = None
        self._force_state = {"source": "unavailable", "status": "unread", "error": "", "calibration": None}

    def _transport_state_lock(self):
        transport = None if self._stream is None else self._stream._transport
        return getattr(transport, "_state_lock", nullcontext())

    def _invalidate_force(self, status="unread", error=""):
        with self._lock:
            self._force_revision += 1
            self._force_generation = None
            self._force_device_data = None
            self._force_state = {"source": "unavailable", "status": status, "error": error, "calibration": None}

    def _clear_force_baseline(self):
        """Clear local baseline output state; caller holds _lock."""
        self._force_baseline = None
        self._force_baseline_id = None
        self._force_baseline_revision += 1

    def _sync_force_connection(self):
        """Track live identity even while coefficients are absent or reading."""
        stream = self._stream
        transport = None if stream is None else stream._transport
        key = ((transport, transport.connection_generation)
               if self._started and not self._stop.is_set()
               and transport is not None and transport.connected else None)
        previous = self._force_connection_key
        if (key is None and previous is None) or (
                key is not None and previous is not None
                and key[0] is previous[0] and key[1] == previous[1]):
            return
        self._force_connection_key = key
        self._force_connection_id = (None if key is None else
                                     f"{self._force_session_id}:{uuid4().hex}:{key[1]}")
        self._force_read_lock = None if key is None else threading.Lock()
        self._clear_force_baseline()
        if previous is not None:
            self._invalidate_force("disconnected", "connection or parameters changed during read")

    def _has_legacy_force_reference(self) -> bool:
        # Connection identity and the transport's version belong to the same
        # observation. The transport resets its version on every new generation.
        return (self._force_connection_key is not None and self.config.include_tactile
                and _uses_legacy_force_reference(self._stream.firmware_version, self.config.side))

    def _force_snapshot(self):
        with self._lock, self._transport_state_lock():
            self._sync_force_connection()
            if self._force_state["source"] != "device" and self._has_legacy_force_reference():
                state = {"source": "reference", "status": "ready", "error": "",
                         "calibration": copy.deepcopy(_LEGACY_FORCE_REFERENCE)}
            else:
                state = copy.deepcopy(self._force_state)
            state.update(connection_id=self._force_connection_id,
                         baseline_id=self._force_baseline_id,
                         baseline_ready=(self._force_baseline is not None
                                         or state["source"] == "reference"))
            return state

    @property
    def force_calibration_status(self):
        return self._force_snapshot()

    def set_force_baseline(self, baseline, *, connection_id=None, baseline_id=None) -> str | None:
        """Apply a measured local baseline to this live connection, without I/O."""
        with self._lock, self._transport_state_lock():
            self._sync_force_connection()
            if self._force_connection_id is None:
                raise StreamClosedError("force baseline requires a started connected engine")
            if not self.config.include_tactile:
                raise ValueError("force baseline requires tactile input")
            if connection_id is not None and connection_id != self._force_connection_id:
                raise ValueError("force baseline connection_id is stale")
            if baseline is None:
                self._clear_force_baseline()
                return None
            measured = np.asarray(baseline, dtype=np.float64)
            if (measured.shape != (16, 16) or not np.all(np.isfinite(measured))
                    or np.any(measured < 0) or np.any(measured > 4095)):
                raise ValueError("baseline must be a finite 16x16 ADC matrix in 0..4095")
            if baseline_id is not None and not isinstance(baseline_id, str):
                raise ValueError("baseline_id must be a string")
            self._force_baseline = measured.astype(np.float32, copy=True)
            self._force_baseline_id = uuid4().hex if baseline_id is None else baseline_id
            self._force_baseline_revision += 1
            return self._force_baseline_id

    def read_force_calibration(self, *, timeout_s=5.0):
        return self._read_force_calibration(timeout_s)

    def _read_force_calibration(self, timeout_s, *, expected_connection_id=None, validate_side=None):
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._lock, self._transport_state_lock():
            self._sync_force_connection()
            stream = self._stream
            if not self._started or stream is None or self._stop.is_set():
                return ForceCalibrationResult(False, error="engine is not started", status="disconnected")
            if not self.config.include_tactile:
                self._invalidate_force("no_tactile", "tactile is disabled")
                return ForceCalibrationResult(False, error="tactile is disabled", status="no_tactile")
            transport = stream._transport
            connection_id = self._force_connection_id
            if connection_id is None and transport.connection_generation != 0:
                return ForceCalibrationResult(False, error="transport is disconnected", status="disconnected")
            if expected_connection_id is not None and connection_id != expected_connection_id:
                return ForceCalibrationResult(False, error="connection changed", status="disconnected")
            wait_for_version = stream.firmware_version is None

        if wait_for_version:
            stream.wait_for_version(max(0.0, deadline - time.monotonic()))

        with self._lock, self._transport_state_lock():
            self._sync_force_connection()
            if (self._stream is not stream or stream._transport is not transport
                    or self._force_connection_id is None
                    or (connection_id is not None and connection_id != self._force_connection_id)
                    or (connection_id is None and transport.connection_generation != 1)):
                return ForceCalibrationResult(False, error="connection changed or is unavailable",
                                              status="disconnected")
            if validate_side is not None:
                validate_side(stream.firmware_version)
            if self._has_legacy_force_reference():
                return self._reference_force_result()
            if stream.firmware_version is None:
                return ForceCalibrationResult(False, error="firmware version was not announced",
                                              status="timeout")
            generation = transport.connection_generation
            connection_id = self._force_connection_id
            read_lock = self._force_read_lock

        # Hold the connection's slot through publication as well as I/O.
        acquired = read_lock.acquire(timeout=max(0.0, deadline - time.monotonic()))
        try:
            with self._lock, self._transport_state_lock():
                self._sync_force_connection()
                if connection_id != self._force_connection_id:
                    return ForceCalibrationResult(False, error="connection changed during read",
                                                  status="disconnected")
                if not acquired:
                    return ForceCalibrationResult(False, error="parameter channel busy",
                                                  status="timeout")
                if self._has_legacy_force_reference():
                    return self._reference_force_result()
                if self._force_state["calibration"] is None:
                    self._invalidate_force("reading")
                revision = self._force_revision
            result, silent = self._read_force_calibration_result(
                transport, generation, max(0.0, deadline - time.monotonic()))
            with self._lock, self._transport_state_lock():
                self._sync_force_connection()
                if revision != self._force_revision or connection_id != self._force_connection_id:
                    return ForceCalibrationResult(False, data=result.data, status="disconnected",
                                                  error="connection or parameters changed during read")
                source = "device"
                if silent:
                    if self._force_state["source"] == "device":
                        return ForceCalibrationResult(True, data=self._force_device_data,
                                                      calibration=copy.deepcopy(self._force_state["calibration"]),
                                                      status="ready")
                    result = self._reference_force_result()
                    source = "reference"
                elif result.status == "timeout" and self._force_state["calibration"] is not None:
                    return result
                self._force_revision += 1
                self._force_generation = generation
                self._force_device_data = result.data if result.ok and source == "device" else None
                self._force_state = {
                    "source": source if result.ok else "unavailable",
                    "status": result.status, "error": result.error,
                    "calibration": copy.deepcopy(result.calibration),
                }
                return result
        finally:
            if acquired:
                read_lock.release()

    @staticmethod
    def _reference_force_result():
        return ForceCalibrationResult(True, calibration=copy.deepcopy(_LEGACY_FORCE_REFERENCE),
                                      data=_LEGACY_FORCE_REFERENCE_DATA, status="ready")

    def _read_force_calibration_result(self, transport, generation, timeout_s):
        data = None
        try:
            raw = transport.read_force_raw(timeout_s=timeout_s, generation=generation)
            data = raw.data
            if not raw.ok:
                failure = getattr(raw, "failure", None)
                status = ("timeout" if failure in ("no_ack", "busy", "timeout")
                          else "disconnected" if failure == "disconnected" else "invalid")
                return ForceCalibrationResult(False, data=data, error=raw.message,
                                              status=status), failure == "no_ack"
            if not data or all(b == 0xff for b in data):
                return ForceCalibrationResult(False, data=data, error="parameter block is empty",
                                              status="empty"), False
            calibration = decode_force_parameters(data, expected_side=self.config.side)
            return ForceCalibrationResult(True, calibration=calibration, data=data, status="ready"), False
        except Exception as exc:
            return ForceCalibrationResult(False, data=data, error=str(exc), status="invalid"), False
