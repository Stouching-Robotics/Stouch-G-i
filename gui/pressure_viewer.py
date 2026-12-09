"""Qt pressure-only display shared by the desktop launchers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDialog, QGroupBox, QHBoxLayout, QHeaderView,
    QLabel, QPushButton, QTableView, QVBoxLayout,
)

from common.errors import DeviceNotFoundError, StreamClosedError, StreamTimeoutError
from common.i18n import L
from gui import versioned_window_title
from gui.rendering.tactile import palm_out_column
from glove_io.device_registry import link_kind_of, list_matching_ports, probe_link_sides

if TYPE_CHECKING:
    from gui.pressure_monitor import PressureFrame

_SIZE = 16
_MISSING = "—"



@dataclass(frozen=True)
class _Reading:
    connected: bool = False
    frame: PressureFrame | None = None
    baseline_available: bool = False
    baseline_message: str = ""
    error: str = ""


@dataclass
class _Baseline:
    connection_id: str
    deadline: float
    scans: list[np.ndarray] = field(default_factory=list)
    last_identity: tuple[int, int] | None = None

    def add(self, frame) -> None:
        identity = (frame.sequence, frame.timestamp_us)
        adc = _matrix(frame.tactile_adc)
        if (frame.tactile_fresh and identity != self.last_identity and adc is not None
                and np.isfinite(adc).all() and np.all((adc >= 0) & (adc <= 4095))):
            self.scans.append(adc.copy())
            self.last_identity = identity


class _PressureSession:
    """Own the two per-hand monitors and publish their readings to the Qt timer."""

    def __init__(self, registry: Path, monitor_factory, *, serials=None, links=None):
        self._registry = registry
        self._monitor_factory = monitor_factory
        self._serials = {side: str(serial).strip().upper()
                         for side, serial in (serials or {}).items() if serial}
        self._links = dict(links or {})
        self._link_lock = Lock()
        self._active_monitors = {}
        self._lock = Lock()
        self._stop = Event()
        self._readings = {side: _Reading() for side in ("left", "right")}
        self._baseline_requests: dict[str, str] = {}
        self._threads = []
        self._close_errors: dict[str, str] = {}
        self._close_retries = {side: Event() for side in self._readings}

    def start(self) -> None:
        for side in self._readings:
            worker = Thread(target=self._run, args=(side,), name=f"PressureView-{side}", daemon=True)
            worker.start()
            self._threads.append(worker)

    def request_close(self) -> None:
        self._stop.set()
        with self._lock:
            for side in self._close_errors:
                self._close_retries[side].set()
            self._close_errors.clear()

    def close_status(self) -> tuple[bool, dict[str, str]]:
        with self._lock:
            return not any(worker.is_alive() for worker in self._threads), dict(self._close_errors)

    def close(self) -> None:
        """Join both workers, or report an unreleased connection to the caller."""
        self.request_close()
        while True:
            done, errors = self.close_status()
            if errors:
                raise StreamClosedError("\n".join(f"{side}: {error}" for side, error in errors.items()))
            if done:
                return
            for worker in self._threads:
                worker.join(timeout=.05)

    def readings(self) -> dict[str, _Reading]:
        with self._lock:
            return dict(self._readings)

    def capture_unloaded(self, side: str) -> None:
        with self._lock:
            reading = self._readings[side]
            if not reading.baseline_available or side in self._baseline_requests:
                raise ValueError(L("当前无法采集空载基线。", "The unloaded baseline cannot be captured now."))
            self._baseline_requests[side] = reading.frame.connection_id

    def _release(self, side: str, monitor) -> None:
        retry = self._close_retries[side]
        while True:
            try:
                monitor.close()
            except Exception as exc:
                with self._lock:
                    message = str(exc) or type(exc).__name__
                    self._close_errors[side] = message
                    self._readings[side] = _Reading(error=message)
                retry.wait()
                retry.clear()
                continue
            with self._link_lock:
                self._active_monitors.pop(side, None)
            return

    def _discover(self, side: str) -> bool:
        with self._link_lock:
            if self._stop.is_set():
                return False
            if side in self._serials:
                return False
            known = set(self._serials.values())
            active = {monitor.port for monitor in self._active_monitors.values()}
            candidates = []
            for port in list_matching_ports():
                serial = str(port.serial_number or "").strip().upper()
                if serial and serial not in known and port.device not in active:
                    candidates.append(port)
            if not candidates:
                return False
            named = probe_link_sides(candidates)
            for port in candidates:
                found = named.get(port.device)
                if found in self._readings and found not in self._serials and found not in self._active_monitors:
                    self._serials[found] = str(port.serial_number).strip().upper()
                    self._links[found] = link_kind_of(port) or "auto"
            return side in self._serials

    def _run(self, side: str) -> None:
        while not self._stop.is_set():
            monitor = None
            error = None
            try:
                with self._link_lock:
                    if self._stop.is_set():
                        return
                    monitor = self._monitor_factory(
                        side, registry=self._registry, serial_number=self._serials.get(side),
                        link=self._links.get(side, "auto"))
                    self._active_monitors[side] = monitor
                    monitor.start()
                self._consume(side, monitor)
            except (OSError, RuntimeError, ValueError) as exc:
                error = exc
                with self._lock:
                    self._baseline_requests.pop(side, None)
                    self._readings[side] = _Reading(error=str(exc))
            finally:
                if monitor is not None:
                    self._release(side, monitor)
            if isinstance(error, DeviceNotFoundError):
                try:
                    if self._discover(side):
                        continue
                except (OSError, RuntimeError, ValueError) as exc:
                    with self._lock:
                        self._readings[side] = _Reading(error=str(exc))
            if self._stop.wait(1.0):
                return

    def _consume(self, side: str, monitor) -> None:
        capture = None
        capture_message = ""
        last_scan = None
        while not self._stop.is_set():
            try:
                frame = monitor.read(timeout=.20)
                last_scan = monotonic()
            except StreamTimeoutError:
                frame = monitor.latest()
            connected = monitor.connected
            if not connected or last_scan is None or monotonic() - last_scan > 1.0:
                frame = None

            with self._lock:
                requested = self._baseline_requests.pop(side, None)
            if requested is not None:
                capture = _Baseline(requested, monotonic() + 5.)
                capture_message = ""

            if capture is not None:
                if not connected or (frame is not None and frame.connection_id != capture.connection_id):
                    capture = None
                    capture_message = L("连接已变化，请重新采集空载基线。",
                                        "Connection changed. Capture a new unloaded baseline.")
                elif monotonic() >= capture.deadline:
                    capture = None
                    capture_message = L("压力样本不足，请重试。", "Too few pressure scans. Try again.")
                elif frame is not None:
                    capture.add(frame)
                    if len(capture.scans) == 32:
                        try:
                            monitor.set_force_baseline(np.median(capture.scans, axis=0),
                                                       connection_id=capture.connection_id)
                        except (RuntimeError, ValueError) as exc:
                            capture_message = str(exc)
                        else:
                            capture_message = L("已采集空载基线。", "Unloaded baseline captured.")
                            frame = monitor.latest()
                        capture = None
            if capture is not None:
                count = len(capture.scans)
                capture_message = L(f"保持空载 · {count}/32", f"Keep unloaded · {count}/32")

            preparation = monitor.force_calibration_status
            calibration = preparation.get("calibration") or {}
            baseline_available = (connected and frame is not None and capture is None
                                  and preparation["source"] == "device"
                                  and preparation["connection_id"] == frame.connection_id
                                  and calibration.get("model") == "delta_adc")
            with self._lock:
                self._readings[side] = _Reading(
                    connected, frame, baseline_available, capture_message)


def _heat_colors() -> tuple[tuple[QColor, QColor], ...]:
    stops = ((32, 49, 83), (32, 112, 126), (77, 170, 130), (243, 204, 116))
    colors = []
    for level in range(64):
        segment, fraction = divmod(level * 3 / 64, 1)
        low, high = stops[int(segment):int(segment) + 2]
        rgb = tuple(round(a + (b - a) * fraction) for a, b in zip(low, high))
        linear = [((value / 255 + .055) / 1.055) ** 2.4 for value in rgb]
        luminance = sum(value * weight for value, weight in zip(linear, (.2126, .7152, .0722)))
        foreground = QColor("#000000" if luminance >= .179 else "#ffffff")
        colors.append((QColor(*rgb), foreground))
    return tuple(colors)


_HEAT_COLORS = _heat_colors()


class _MatrixModel(QAbstractTableModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._values = None
        self._show_force = False
        self._maximum = 4095.

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else _SIZE

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else _SIZE

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole:
            if orientation == Qt.Orientation.Horizontal:
                section = palm_out_column(section, _SIZE)
            return str(section)
        return None

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        col = palm_out_column(index.column(), _SIZE)
        value = None if self._values is None else self._values[index.row(), col]
        valid = value is not None and np.isfinite(value)
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.AccessibleTextRole):
            if not valid:
                return _MISSING
            return f"{value:.2f}" if self._show_force else f"{value:.0f}"
        if role == Qt.ItemDataRole.TextAlignmentRole:
            return Qt.AlignmentFlag.AlignCenter
        if valid and role in (Qt.ItemDataRole.BackgroundRole, Qt.ItemDataRole.ForegroundRole):
            level = min(63, max(0, int(63 * value / self._maximum)))
            return _HEAT_COLORS[level][role == Qt.ItemDataRole.ForegroundRole]
        return None

    def update_values(self, values, show_force: bool, maximum: float) -> None:
        if (values is self._values and show_force == self._show_force
                and maximum == self._maximum):
            return
        self._values = values
        self._show_force = show_force
        self._maximum = maximum
        self.dataChanged.emit(self.index(0, 0), self.index(_SIZE - 1, _SIZE - 1))


def _matrix(value):
    if value is None:
        return None
    values = np.asarray(value)
    return values if values.shape == (_SIZE, _SIZE) else None


def _force_source(source: str) -> str:
    if source == "device":
        return L("设备拟合参数", "Device calibration")
    if source == "reference":
        return L("SDK 默认参考参数", "SDK reference")
    return L("不可用", "Unavailable")


def _force_status(status: str) -> str:
    return {
        "unread": L("等待读取力值参数", "Waiting for force calibration"),
        "reading": L("正在读取力值参数", "Reading force calibration"),
        "no_tactile": L("等待压力帧", "Waiting for pressure data"),
        "no_baseline": L("需要采集空载基线", "Unloaded baseline required"),
        "collecting_baseline": L("正在采集空载基线", "Collecting unloaded baseline"),
        "ready": L("可用", "Ready"),
    }.get(status, status)


class _HandPanel(QGroupBox):
    def __init__(self, side: str):
        super().__init__(L("左手", "Left glove") if side == "left" else L("右手", "Right glove"))
        self.adc = self.force = None
        root = QVBoxLayout(self)
        self.device = QLabel()
        self.device.setWordWrap(True)
        root.addWidget(self.device)
        self.source = QLabel()
        self.source.setWordWrap(True)
        root.addWidget(self.source)
        self.error = QLabel()
        self.error.setWordWrap(True)
        self.error.hide()
        root.addWidget(self.error)

        self.table = QTableView()
        self.table.setAccessibleName(L(f"{self.title()}压力网格", f"{self.title()} pressure grid"))
        self.model = _MatrixModel(self.table)
        self.table.setModel(self.model)
        self.table.setMinimumSize(330, 340)
        self.table.setAlternatingRowColors(True)
        for header in (self.table.horizontalHeader(), self.table.verticalHeader()):
            header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
            header.setHighlightSections(False)
        self.table.setCurrentIndex(self.model.index(0, 0))
        self.table.selectionModel().currentChanged.connect(self._show_cell)
        root.addWidget(self.table, 1)

        self.cell = QLabel()
        self.cell.setWordWrap(True)
        root.addWidget(self.cell)
        self.baseline = QPushButton(L("采集空载基线", "Capture unloaded baseline"))
        self.baseline.setToolTip(L("请先让这只手套完全卸载，再开始采集。",
                                   "Remove all load from this glove before capturing."))
        root.addWidget(self.baseline)

    def _show_cell(self, *_args) -> None:
        index = self.table.currentIndex()
        if not index.isValid():
            return
        row = index.row()
        col = palm_out_column(index.column(), _SIZE)
        adc = self.adc[row, col] if self.adc is not None else np.nan
        force = self.force[row, col] if self.force is not None else np.nan
        adc_text = f"{adc:.0f}" if np.isfinite(adc) else _MISSING
        force_text = f"{force:.3f} N" if np.isfinite(force) else _MISSING
        self.cell.setText(L(f"行 {row} · 列 {col}    ADC {adc_text}    力值 {force_text}",
                            f"Row {row} · Col {col}    ADC {adc_text}    Force {force_text}"))

    def update_reading(self, sample: _Reading, show_force: bool, maximum: float) -> None:
        frame = sample.frame
        self.adc = _matrix(frame.tactile_adc) if frame is not None else None
        self.force = _matrix(frame.force_n) if frame is not None else None
        device = L("未连接", "Disconnected")
        if sample.connected:
            device = L("已连接 · 等待压力帧", "Connected · Waiting for pressure")
            if frame is not None:
                device = f"{frame.port} · {frame.link_kind.upper()} · {frame.firmware_version}"
        self.device.setText(device)

        source = _force_source(frame.force_source if frame is not None else "")
        status = _force_status(frame.force_status) if frame is not None else ""
        source_text = L(f"力值来源 · {source}", f"Force source · {source}")
        self.source.setText(f"{source_text} · {status}" if status else source_text)
        feedback = sample.baseline_message or sample.error or (frame.force_error if frame is not None else "")
        self.error.setText(feedback)
        self.error.setVisible(bool(feedback))
        self.baseline.setEnabled(sample.baseline_available)
        self.model.update_values(self.force if show_force else self.adc, show_force, maximum)
        self._show_cell()


class PressureViewer(QDialog):
    """Keep all device work in the pressure monitor and render its snapshots."""

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self._session = session
        self._return_to_selector = False
        self._closing_result = None
        self._shutdown_confirmed = False
        self.setWindowTitle(versioned_window_title(L("仅看压力", "Pressure Viewer")))
        self.resize(1100, 620)
        root = QVBoxLayout(self)
        controls = QHBoxLayout()
        root.addLayout(controls)
        self.units = QComboBox()
        self.units.setAccessibleName(L("压力网格单位", "Pressure grid units"))
        self.units.addItem("ADC", False)
        self.units.addItem(L("力值（N）", "Force (N)"), True)
        controls.addWidget(self.units)
        self.scale = QLabel()
        controls.addWidget(self.scale)
        controls.addStretch(1)
        self._back_button = QPushButton(L("返回模式选择", "Back to mode selection"))
        self._back_button.clicked.connect(self._back)
        controls.addWidget(self._back_button)
        self.action_error = QLabel()
        self.action_error.setWordWrap(True)
        self.action_error.hide()
        root.addWidget(self.action_error)
        hands = QHBoxLayout()
        root.addLayout(hands, 1)
        self._panels = {side: _HandPanel(side) for side in ("left", "right")}
        for side, panel in self._panels.items():
            panel.baseline.clicked.connect(lambda _=False, side=side: self._capture_baseline(side))
            hands.addWidget(panel, 1)

        self._timer = QTimer(self)
        self._timer.setInterval(67)
        self._timer.timeout.connect(self._refresh)
        self.units.currentIndexChanged.connect(self._refresh)
        self.finished.connect(self._timer.stop)

    @property
    def result_mode(self) -> int | str:
        return "selector" if self._return_to_selector else 0

    def start_display(self) -> None:
        self._refresh()
        self._timer.start()

    def _back(self) -> None:
        result = self._closing_result
        self._request_exit(QDialog.DialogCode.Accepted if result is None else result)

    def reject(self) -> None:
        self._request_exit(QDialog.DialogCode.Rejected)

    def closeEvent(self, event) -> None:
        if self._shutdown_confirmed:
            event.accept()
        else:
            event.ignore()
            self.reject()

    def _request_exit(self, result) -> None:
        self._closing_result = result
        self.units.setEnabled(False)
        for panel in self._panels.values():
            panel.baseline.setEnabled(False)
        self._session.request_close()
        self._check_close()

    def _check_close(self) -> None:
        done, errors = self._session.close_status()
        if done and not errors:
            self._shutdown_confirmed = True
            self._return_to_selector = self._closing_result == QDialog.DialogCode.Accepted
            self.done(self._closing_result)
            return
        self._back_button.setEnabled(bool(errors))
        if errors:
            self._back_button.setText(L("重试释放连接", "Retry release"))
            title = L("串口尚未释放，请重试。", "Serial connections are still held. Retry release.")
            details = [f"{self._panels[side].title()} · {error}" for side, error in errors.items()]
            message = "\n".join([title, *details])
        else:
            message = L("正在关闭压力连接…", "Releasing pressure connections…")
        self.action_error.setText(message)
        self.action_error.show()

    def _capture_baseline(self, side: str) -> None:
        try:
            self._session.capture_unloaded(side)
        except (OSError, RuntimeError, ValueError) as exc:
            self.action_error.setText(str(exc))
            self.action_error.show()
        else:
            self.action_error.hide()

    def _refresh(self, *_args) -> None:
        if self._closing_result is not None:
            self._check_close()
            return
        readings = self._session.readings()
        show_force = bool(self.units.currentData())
        maximum = 4095.
        if show_force:
            maximum = 1.
            for reading in readings.values():
                matrix = _matrix(reading.frame.force_n) if reading.frame is not None else None
                if matrix is not None and np.isfinite(matrix).any():
                    maximum = max(maximum, float(matrix[np.isfinite(matrix)].max()))
        self.scale.setText(f"0–{maximum:.2f} N" if show_force else "0–4095 ADC")
        for side, panel in self._panels.items():
            panel.update_reading(readings[side], show_force, maximum)


def run_pressure_viewer(registry: Path, *, serials=None, links=None) -> int | str:
    """Run a pressure-only session. Back returns to the ordinary launcher."""
    from gui.pressure_monitor import PressureMonitor

    app = QApplication.instance() or QApplication([])
    session = _PressureSession(registry, PressureMonitor, serials=serials, links=links)
    try:
        session.start()
        viewer = PressureViewer(session)
        viewer.start_display()
        viewer.exec()
        return viewer.result_mode
    finally:
        session.close()
