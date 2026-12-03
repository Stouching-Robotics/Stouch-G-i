"""Embedded 16-channel raw quaternion chart for the Qt viewer."""

from functools import partial
from math import ceil
from numbers import Integral
from struct import pack

import numpy as np
from numpy.typing import ArrayLike
from PySide6.QtCore import QByteArray, QDataStream, QPointF, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QHBoxLayout, QLabel, QRadioButton, QVBoxLayout, QWidget

from common.i18n import L


_SIDES = ("left", "right")
_CHANNELS = 16
_COMPONENTS = "WXYZ"
_COLORS = ("#38bdf8", "#fb923c", "#4ade80", "#f87171")
_WINDOW_US = 10_000_000
_VALUE_SPAN = 2.2  # Centered at zero, matching the V1.7 chart's ±1.1 range.
_GAP_US = 100_000
_CAPACITY = 4096  # Ten seconds at up to 400 Hz, with headroom at the nominal 60 Hz.
_REPAINT_MS = 16
_CLOCK_MODULUS = 1 << 32
_MASK_BITS = 1 << np.arange(_CHANNELS, dtype=np.uint16)


class _History:
    def __init__(self):
        self._times = np.empty(_CAPACITY, dtype=np.int64)
        self._values = np.empty((_CAPACITY, _CHANNELS, 4), dtype=np.float32)
        self._gaps = np.empty(_CAPACITY, dtype=bool)
        self.clear()

    def clear(self):
        self._next = self._count = self._elapsed_us = 0
        self._previous_us = None

    def append(self, timestamp_us, wxyz, gap):
        delta = 0
        if self._previous_us is not None:
            delta = (timestamp_us - self._previous_us) % _CLOCK_MODULUS
            if not delta:
                return False  # The viewer may poll the same frame more than once.
            if delta >= _CLOCK_MODULUS // 2:
                self.clear()
                delta = 0
        self._previous_us = timestamp_us
        self._elapsed_us += delta
        self._times[self._next] = self._elapsed_us
        self._values[self._next] = wxyz
        self._gaps[self._next] = gap or delta >= _GAP_US
        self._next = (self._next + 1) % _CAPACITY
        self._count = min(self._count + 1, _CAPACITY)
        return True

    def snapshot(self):
        indices = np.arange(self._next - self._count, self._next) % _CAPACITY
        times = self._times[indices] - self._elapsed_us
        start = np.searchsorted(times, -_WINDOW_US)
        indices = indices[start:]
        return times[start:], self._values[indices], self._gaps[indices]


def _polygon(points):
    # Stream QPointF coordinates in bulk to avoid creating Python Qt wrappers
    # for each sample. QPolygonF streams a point count followed by double pairs.
    data = pack("<I", len(points)) + points.astype("<f8", copy=False).tobytes()
    stream = QDataStream(QByteArray(data))
    stream.setByteOrder(QDataStream.ByteOrder.LittleEndian)
    polygon = QPolygonF()
    stream >> polygon
    return polygon


def _draw_curve(painter, x, y, gaps):
    finite = np.isfinite(y)
    connected = finite[:-1] & finite[1:] & ~gaps[1:]
    starts = np.flatnonzero(finite & ~np.r_[False, connected])
    ends = np.flatnonzero(finite & ~np.r_[connected, False]) + 1
    points = np.column_stack((x, y))
    isolated = ends - starts == 1
    if isolated.any():
        painter.drawPoints(_polygon(points[starts[isolated]]))
    for start, end in zip(starts[~isolated], ends[~isolated]):
        painter.drawPolyline(_polygon(points[start:end]))


class _ImuCanvas(QWidget):
    def __init__(self, history, parent):
        super().__init__(parent)
        self.history = history
        self._background = None
        self._background_key = None
        self._plots = []
        self._pens = [QPen(QColor(color), 1.0) for color in _COLORS]
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)

    def minimumSizeHint(self):
        metrics = self.fontMetrics()
        axis_labels = metrics.horizontalAdvance("−1−100")
        return QSize(4 * (axis_labels + 19) + 20, 4 * (2 * metrics.height() + 24) + 20)

    def _build_background(self, dpr):
        background = QPixmap(ceil(self.width() * dpr), ceil(self.height() * dpr))
        background.setDevicePixelRatio(dpr)
        background.fill(QColor("#121826"))
        painter = QPainter(background)
        painter.setFont(self.font())
        metrics = painter.fontMetrics()
        label_height = metrics.height()
        axis_width = metrics.horizontalAdvance("−1") + 8
        gap = 4
        width = (self.width() - 5 * gap) / 4
        height = (self.height() - 5 * gap) / 4
        self._plots = []
        for channel in range(_CHANNELS):
            row, column = divmod(channel, 4)
            cell = QRectF(gap + column * (width + gap),
                          gap + row * (height + gap), width, height)
            plot = cell.adjusted(axis_width, label_height + 6, -5, -label_height - 2)
            if plot.isEmpty():
                break
            self._plots.append(plot)
            painter.fillRect(cell, QColor("#0b1520"))
            painter.setPen(QColor("#26384d"))
            painter.drawRect(cell)
            painter.drawRect(plot)
            for step in range(1, 4):
                x = plot.left() + plot.width() * step / 4
                painter.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
            for value, text in ((1, "1"), (0, "0"), (-1, "−1")):
                y = plot.center().y() - value * plot.height() / _VALUE_SPAN
                painter.setPen(QColor("#30455e"))
                painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
                painter.setPen(QColor("#a9bdd2"))
                label = QRectF(cell.left(), y - label_height / 2, axis_width - 4,
                               label_height)
                painter.drawText(
                    label, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, text
                )
            painter.setPen(QColor("#dce8f5"))
            painter.drawText(QPointF(cell.left() + 5, cell.top() + metrics.ascent() + 2),
                             f"IMU {channel:02d}")
            painter.setPen(QColor("#a9bdd2"))
            ticks = QRectF(plot.left(), plot.bottom() + 1, plot.width(), label_height)
            painter.drawText(ticks, Qt.AlignmentFlag.AlignLeft, "−10")
            painter.drawText(ticks, Qt.AlignmentFlag.AlignRight, "0")
        painter.end()
        self._background = background

    def paintEvent(self, event):
        dpr = self.devicePixelRatioF()
        background_key = (self.size(), dpr, self.font().key())
        if self._background is None or background_key != self._background_key:
            self._build_background(dpr)
            self._background_key = background_key
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._background)
        times, wxyz, gaps = self.history.snapshot()
        if times.size:
            fractions = times / _WINDOW_US + 1.0
            for channel, plot in enumerate(self._plots):
                painter.setClipRect(plot.adjusted(-0.5, 0, 0.5, 0))
                x = plot.left() + fractions * plot.width()
                y = plot.center().y() - wxyz[:, channel] * (plot.height() / _VALUE_SPAN)
                for component, pen in enumerate(self._pens):
                    painter.setPen(pen)
                    _draw_curve(painter, x, y[:, component], gaps)
        painter.end()


class RawImuChart(QWidget):
    """Embeddable chart. Call its methods on the Qt GUI thread."""

    def __init__(self, parent: QWidget | None = None, *, present_sides=_SIDES, poll=None):
        super().__init__(parent)
        present = set(present_sides)
        if not present.issubset(_SIDES):
            raise ValueError("present_sides must contain only 'left' and/or 'right'")
        self._selected_side = "right" if present == {"right"} else "left"
        self._history = {side: _History() for side in _SIDES}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)
        header = QHBoxLayout()
        self._buttons = {}
        for side in _SIDES:
            button = QRadioButton(self)
            button.setEnabled(side in present)
            button.setChecked(side == self.selected_side)
            button.toggled.connect(partial(self._hand_toggled, side))
            self._buttons[side] = button
            header.addWidget(button)
        header.addStretch(1)
        for component, color in zip(_COMPONENTS, _COLORS):
            label = QLabel(component, self)
            label.setStyleSheet(f"color: {color}; border-bottom: 2px solid {color};")
            header.addWidget(label)
        layout.addLayout(header)

        self._canvas = _ImuCanvas(self._history[self.selected_side], self)
        layout.addWidget(self._canvas, 1)
        self._time_label = QLabel(self)
        layout.addWidget(self._time_label)

        self._feed_state = "waiting"
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(_REPAINT_MS)
        if poll is not None:
            self._poll_timer.timeout.connect(poll)
        self._has_feed = poll is not None
        self._repaint_pending = False
        self._repaint_timer = QTimer(self)
        self._repaint_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._repaint_timer.setInterval(_REPAINT_MS)
        self._repaint_timer.timeout.connect(self._refresh_canvas)
        self.retranslate()

    @property
    def selected_side(self) -> str:
        return self._selected_side

    def set_hand(self, side: str) -> None:
        """Select an available hand."""
        button = self._buttons[side]
        if button.isEnabledTo(self):
            button.setChecked(True)

    def _hand_toggled(self, side, checked):
        if checked:
            self._selected_side = side
            self._canvas.history = self._history[side]
            self._canvas.update()

    def retranslate(self) -> None:
        self._buttons["left"].setText(L("左手", "Left hand"))
        self._buttons["right"].setText(L("右手", "Right hand"))
        self._update_feed_label()
        self._canvas.setAccessibleName(L("原始 IMU 四元数曲线", "Raw IMU quaternion chart"))

    def set_feed_state(self, state):
        if state != self._feed_state:
            self._feed_state = state
            self._update_feed_label()

    def _update_feed_label(self):
        label = L("设备时间（秒，最新帧为 0）", "Device time (s, latest frame at 0)")
        if self._feed_state == "waiting":
            label += L(" · 等待 IMU 数据", " · Waiting for IMU data")
        elif self._feed_state == "stale":
            label += L(" · 数据已中断，显示最后一帧", " · No recent data, showing last frame")
        self._time_label.setText(label)

    def append_frame(
        self, side: str, device_timestamp_us: int, quaternions_xyzw: ArrayLike,
        valid_mask: ArrayLike | int | None = None, *, gap: bool = False,
    ) -> None:
        """Record a raw 16×4 XYZW frame on the device's uint32 µs timeline.

        The mask is a 16-element array or wire bitfield. Pass the presence mask
        to display every reported quaternion. Absent and non-finite channels
        break their traces. Use gap=True for a known break before this frame.
        """
        history = self._history[side]
        timestamp = int(device_timestamp_us)
        if not 0 <= timestamp < _CLOCK_MODULUS:
            raise ValueError("device_timestamp_us must be a uint32 timestamp")
        values = np.asarray(quaternions_xyzw, dtype=np.float32)
        if values.shape != (_CHANNELS, 4):
            raise ValueError("quaternions_xyzw must have shape (16, 4)")
        wxyz = np.roll(values, 1, axis=1)
        drawable = np.isfinite(wxyz).all(axis=1)
        if isinstance(valid_mask, Integral):
            drawable &= (_MASK_BITS & (int(valid_mask) & 0xFFFF)) != 0
        elif valid_mask is not None:
            mask = np.asarray(valid_mask, dtype=bool)
            if mask.shape != (_CHANNELS,):
                raise ValueError("valid_mask must have shape (16,) or be a bitfield")
            drawable &= mask
        wxyz[~drawable] = np.nan
        if history.append(timestamp, wxyz, gap) and side == self.selected_side and self.isVisible():
            self._repaint_pending = True
            if not self._repaint_timer.isActive():
                self._refresh_canvas()
                self._repaint_timer.start()

    def _refresh_canvas(self):
        if self._repaint_pending:
            self._repaint_pending = False
            self._canvas.update()
        else:
            self._repaint_timer.stop()

    def clear(self, side: str | None = None) -> None:
        """Reset one or both timelines when their sources disconnect or change."""
        for hand in _SIDES if side is None else (side,):
            self._history[hand].clear()
        if side is None or side == self.selected_side:
            self._canvas.update()

    def showEvent(self, event):
        super().showEvent(event)
        if self._has_feed:
            self._poll_timer.start()

    def hideEvent(self, event):
        self._poll_timer.stop()
        self._repaint_pending = False
        self._repaint_timer.stop()
        super().hideEvent(event)
