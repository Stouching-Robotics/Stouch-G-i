"""Qt player for recorded glove keypoints and tactile frames."""

from concurrent.futures import Future
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread
import time

from PySide6.QtCore import Qt, QSignalBlocker, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPainter
from PySide6.QtWidgets import (
    QComboBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QPushButton, QSlider,
    QStyle, QStyleOptionSlider, QVBoxLayout, QWidget,
)

from common.i18n import L
from gui import versioned_window_title
from gui.qt_viewer import initial_widescreen_size
from gui.rendering.replay import ReplayRecording


def _read_recording(path):
    recording = ReplayRecording(path)
    return recording, recording.display_frame(0)


class _ReplayWorker:
    """Serialize recording reads without owning any Qt objects."""

    def __init__(self):
        self._jobs = SimpleQueue()
        self._closed = Event()
        self._thread = Thread(target=self._work, name="glove-replay", daemon=True)
        self._thread.start()

    def submit(self, function, *args):
        future = Future()
        if self._closed.is_set():
            future.cancel()
        else:
            self._jobs.put((future, function, args))
        return future

    def close(self):
        self._closed.set()
        while True:
            try:
                job = self._jobs.get_nowait()
            except Empty:
                break
            if job is not None:
                job[0].cancel()
        self._jobs.put(None)

    def _work(self):
        while (job := self._jobs.get()) is not None:
            future, function, args = job
            if self._closed.is_set():
                future.cancel()
            elif future.set_running_or_notify_cancel():
                try:
                    future.set_result(function(*args))
                except Exception as exc:
                    future.set_exception(exc)


def _clock_label(seconds: float) -> str:
    minutes, remaining_ms = divmod(round(seconds * 1000), 60_000)
    secs, millis = divmod(remaining_ms, 1000)
    return f"{minutes:02d}:{secs:02d}.{millis:03d}"


class _SeekSlider(QSlider):
    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            option = QStyleOptionSlider()
            self.initStyleOption(option)
            handle = self.style().subControlRect(
                QStyle.ComplexControl.CC_Slider, option,
                QStyle.SubControl.SC_SliderHandle, self)
            position = event.position().toPoint()
            if not handle.contains(position):
                groove = self.style().subControlRect(
                    QStyle.ComplexControl.CC_Slider, option,
                    QStyle.SubControl.SC_SliderGroove, self)
                offset = position.x() - groove.x() - handle.width() // 2
                self.setValue(QStyle.sliderValueFromPosition(
                    self.minimum(), self.maximum(), offset,
                    max(1, groove.width() - handle.width()), option.upsideDown))
        super().mousePressEvent(event)


def _transport_icon(button, symbol):
    icon = button.style().standardIcon(symbol)
    pixmap = icon.pixmap(button.iconSize(), button.devicePixelRatioF())
    with QPainter(pixmap) as painter:
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
        painter.fillRect(pixmap.rect(), QColor("#cfe0f5"))
    return QIcon(pixmap)


class ReplayControls(QWidget):
    """Recording selection and transport controls shared by both hosts."""

    def __init__(self, parent=None, *, can_export=False, can_return=False):
        super().__init__(parent)
        self.setObjectName("replayControls")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        sources = QHBoxLayout()
        self.recent = QComboBox()
        self.recent.addItem("", None)
        self.recent.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.recent.setMinimumContentsLength(18)
        sources.addWidget(self.recent, 1)
        self.back = None
        if can_return:
            self.back = QPushButton()
            self.back.setObjectName("replayBackToLive")
            self.back.setAutoDefault(False)
            sources.addWidget(self.back)
        layout.addLayout(sources)

        files = QHBoxLayout()
        self.open_file = QPushButton()
        self.open_file.setObjectName("replayOpenFile")
        self.open_folder = QPushButton()
        self.open_folder.setObjectName("replayOpenFolder")
        files.addWidget(self.open_file)
        files.addWidget(self.open_folder)
        self.export_mp4 = None
        if can_export:
            self.export_mp4 = QPushButton()
            self.export_mp4.setObjectName("replayExportMp4")
            self.export_mp4.setAutoDefault(False)
            files.addWidget(self.export_mp4)
        files.addStretch(1)
        layout.addLayout(files)

        self.status = QLabel()
        self.status.setObjectName("replayStatus")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        transport = QHBoxLayout()
        self.play = QPushButton()
        self.play.setObjectName("replayPlayPause")
        self.play_icon = _transport_icon(self.play, QStyle.StandardPixmap.SP_MediaPlay)
        self.pause_icon = _transport_icon(self.play, QStyle.StandardPixmap.SP_MediaPause)
        for button in (self.open_file, self.open_folder, self.play):
            button.setAutoDefault(False)
        transport.addWidget(self.play)
        self.seek = _SeekSlider(Qt.Orientation.Horizontal)
        self.seek.setObjectName("replaySeek")
        self.seek.setRange(0, 0)
        transport.addWidget(self.seek, 1)
        self.time_label = QLabel()
        self.time_label.setObjectName("replayTime")
        transport.addWidget(self.time_label)
        layout.addLayout(transport)
        self.retranslate()

    def retranslate(self):
        self.recent.setAccessibleName(L("最近的录制", "Recent recordings"))
        if self.back is not None:
            self.back.setText(L("返回实时视图", "Back to live view"))
        self.open_file.setText(L("打开录制…", "Open recording…"))
        self.open_file.setToolTip(L(
            "单个 Parquet 只播放该分段。打开 session.json 或会话文件夹可播放整个会话。",
            "A Parquet file plays only that chunk. Open session.json or the session folder to play all chunks."))
        self.open_folder.setText(L("打开会话文件夹…", "Open session folder…"))
        if self.export_mp4 is not None:
            self.export_mp4.setText(L("导出 MP4…", "Export MP4…"))
        self.seek.setAccessibleName(L("回放进度", "Playback position"))


class ReplayPanel(QWidget):
    """Load recorded viewport frames and drive playback on the GUI thread."""

    frame_ready = Signal(object)

    def __init__(self, data_root: Path, read_recent, parent=None, *,
                 export_mp4=None, can_return=False):
        super().__init__(parent)
        self.setObjectName("recordingReplayPanel")
        self.setFont(QFont("Microsoft YaHei UI", 10))
        self.setStyleSheet(
            "QWidget#recordingReplayPanel { background: #121826; color: #cfe0f5; }"
            "QLabel { color: #cfe0f5; background: transparent; }"
            "QComboBox, QPushButton { background: #1b2740; color: #cfe0f5; "
            "border: 1px solid #2e3f5e; border-radius: 4px; padding: 3px 8px; }"
            "QPushButton:hover, QComboBox:hover { background: #24334f; }"
            "QPushButton:disabled { color: #8b9ab4; }"
            "QPushButton:focus, QComboBox:focus { border-color: #759fda; }"
        )
        self._directory = data_root
        self._read_recent = read_recent
        self._open_exporter = export_mp4
        self._recent_task = None
        self._recording = None
        self._elapsed_s = 0.0
        self._clock_origin = 0.0
        self._shown_frame = None
        self._desired_frame = None
        self._frame_task = None
        self._load_task = None
        self._worker = None

        self._timer = QTimer(self, timerType=Qt.TimerType.PreciseTimer, interval=16)
        self._timer.timeout.connect(self._tick)
        self._work_timer = QTimer(self, interval=12)
        self._work_timer.timeout.connect(self._finish_work)

        layout = QVBoxLayout(self)
        controls = self.controls = ReplayControls(
            self, can_export=export_mp4 is not None, can_return=can_return)
        layout.addWidget(controls)
        controls.recent.activated.connect(self._open_recent)
        controls.open_file.clicked.connect(self._choose_file)
        controls.open_folder.clicked.connect(self._choose_folder)
        controls.play.clicked.connect(self._toggle_play)
        controls.seek.valueChanged.connect(self._seek_to)
        controls.seek.sliderReleased.connect(self._reset_clock)
        if controls.export_mp4 is not None:
            controls.export_mp4.clicked.connect(self._export)
        self._show_prompt()
        self._update_recent_prompt()
        self._update_transport()

    def retranslate(self):
        """Refresh text while keeping the current selection and transport state."""
        self.controls.retranslate()
        self._update_recent_prompt()
        self.controls.status.setText(L(*self._status_text))
        self._update_transport_text()

    def activate(self, source=None):
        self.retranslate()
        if source is not None:
            self.open_recording(source)
        elif self._recent_task is None:
            self._recent_task = self._submit(self._read_recent)
            self._update_recent_prompt()

    def _update_recent_prompt(self):
        text = (L("正在扫描录制…", "Finding recordings…") if self._recent_task is not None
                else L("最近的录制", "Recent recordings"))
        combo = self.controls.recent
        with QSignalBlocker(combo):
            combo.setItemText(0, text)

    def _submit(self, function, *args):
        if self._worker is None:
            self._worker = _ReplayWorker()
        future = self._worker.submit(function, *args)
        self._work_timer.start()
        return future

    def _finish_recent(self):
        future = self._recent_task
        if future is None or not future.done():
            return
        self._recent_task = None
        try:
            entries = future.result()
        except OSError:
            entries = []
        combo = self.controls.recent
        with QSignalBlocker(combo):
            combo.clear()
            combo.addItem("", None)
            for label, path in entries:
                combo.addItem(label, path)
        self._update_recent_prompt()
        self._update_transport()

    def _export(self):
        self._timer.stop()
        self._update_transport()
        self._open_exporter(self.window())

    def _open_recent(self, index):
        path = self.controls.recent.itemData(index)
        if path is not None:
            self.open_recording(path)

    def _choose_file(self):
        chosen, _ = QFileDialog.getOpenFileName(
            self, L("打开录制", "Open recording"), str(self._directory),
            L("录制文件", "Recordings") + " (*.parquet session.json)")
        if chosen:
            self.open_recording(Path(chosen))

    def _choose_folder(self):
        chosen = QFileDialog.getExistingDirectory(
            self, L("打开会话文件夹", "Open session folder"), str(self._directory))
        if chosen:
            self.open_recording(Path(chosen))

    def _show_prompt(self):
        self._set_status("打开录制文件或会话以开始回放。", "Open a recording or session to start.")

    def _set_status(self, zh, en, *, tooltip=""):
        self._status_text = zh, en
        self.controls.status.setText(L(zh, en))
        self.controls.status.setToolTip(tooltip)

    def open_recording(self, path: Path | str):
        if self._load_task is not None:
            return
        self._timer.stop()
        source = Path(path).expanduser()
        self._set_status(f"正在读取 {source.name}", f"Opening {source.name}")
        if self._frame_task is not None:
            self._frame_task[1].cancel()
            self._frame_task = None
        self._desired_frame = None
        self._load_task = self._submit(_read_recording, source)
        self._update_transport()

    def _finish_work(self):
        self._finish_recent()
        if self._load_task is not None:
            future = self._load_task
            if not future.done():
                return
            self._load_task = None
            self._finish_load(future)
        if self._frame_task is not None:
            index, future = self._frame_task
            if not future.done():
                return
            self._frame_task = None
            error = future.exception()
            if error is not None:
                if index == self._desired_frame:
                    self._timer.stop()
                    self._desired_frame = None
                    self._set_status(f"回放失败。{error}", f"Playback failed. {error}",
                                     tooltip=str(self._recording.source))
                    self._update_transport()
            elif index == self._desired_frame or self._timer.isActive():
                self._present_frame(index, future.result())
        self._request_frame()
        if self._frame_task is None and self._recent_task is None:
            self._work_timer.stop()

    def _finish_load(self, future):
        # Re-raising a worker exception would attach this GUI frame to its future.
        error = future.exception()
        if error is not None:
            self._set_status(f"读取失败。{error}", f"Could not open recording. {error}")
        else:
            recording, frame = future.result()
            self._recording = recording
            self._elapsed_s = 0.0
            self._present_frame(0, frame)
            source = recording.source
            self._directory = source if source.is_dir() else source.parent
            name = source.parent.name if source.name == "session.json" else source.name
            self._set_status(name, name, tooltip=str(source))
            ticks = min(2_147_483_647, max(1, round(recording.duration_s * 1000)))
            seek = self.controls.seek
            with QSignalBlocker(seek):
                seek.setMaximum(ticks if recording.duration_s > 0 else 0)
                seek.setSingleStep(max(1, seek.maximum() // max(1, round(recording.duration_s))))
                seek.setValue(0)
        self._update_transport()

    def _present_frame(self, index, frame):
        self._shown_frame = index
        self.frame_ready.emit(frame)

    def _request_frame(self):
        if (self._desired_frame is None or self._desired_frame == self._shown_frame
                or self._frame_task is not None or self._load_task is not None):
            return
        index = self._desired_frame
        self._frame_task = index, self._submit(self._recording.display_frame, index)

    def _update_transport(self):
        controls = self.controls
        ready = self._recording is not None and self._load_task is None
        duration = self._recording.duration_s if self._recording is not None else 0.0
        controls.play.setEnabled(ready and duration > 0.0)
        controls.seek.setEnabled(ready and duration > 0.0)
        for widget in (controls.recent, controls.open_file, controls.open_folder):
            widget.setEnabled(self._load_task is None)
        self._update_transport_text()
        if duration > 0:
            with QSignalBlocker(controls.seek):
                controls.seek.setValue(round(self._elapsed_s / duration * controls.seek.maximum()))

    def _update_transport_text(self):
        duration = self._recording.duration_s if self._recording is not None else 0.0
        controls = self.controls
        playing = self._timer.isActive()
        action = L("暂停", "Pause") if playing else L("播放", "Play")
        if controls.play.accessibleName() != action:
            controls.play.setIcon(controls.pause_icon if playing else controls.play_icon)
            controls.play.setAccessibleName(action)
            controls.play.setToolTip(action)
        controls.time_label.setText(f"{_clock_label(self._elapsed_s)} / {_clock_label(duration)}")

    def _toggle_play(self):
        if self._timer.isActive():
            self._tick()
            self._timer.stop()
        elif self._recording is not None and self._recording.duration_s > 0:
            if self._elapsed_s >= self._recording.duration_s:
                self._show_position(0.0)
            self._reset_clock()
            self._timer.start()
        self._update_transport()

    def _reset_clock(self):
        self._clock_origin = time.monotonic() - self._elapsed_s

    def _seek_to(self, value: int):
        maximum = self.controls.seek.maximum()
        if self._recording is None or not maximum:
            return
        self._show_position(self._recording.duration_s * value / maximum)
        self._reset_clock()

    def _tick(self):
        if not self.controls.seek.isSliderDown():
            self._show_position(time.monotonic() - self._clock_origin)

    def _show_position(self, elapsed_s: float):
        duration = self._recording.duration_s
        self._elapsed_s = min(max(elapsed_s, 0.0), duration)
        self._desired_frame = self._recording.frame_at(self._elapsed_s)
        self._request_frame()
        if self._elapsed_s >= duration:
            self._timer.stop()
        self._update_transport()

    def stop(self):
        self._timer.stop()
        self._work_timer.stop()
        if self._worker is not None:
            self._worker.close()
            self._worker = None
        self._recording = None
        self._load_task = None
        self._recent_task = None
        self._frame_task = None
        self._desired_frame = None
        self._shown_frame = None
        self._elapsed_s = 0.0
        self.controls.seek.setRange(0, 0)
        self.controls.recent.setCurrentIndex(0)
        self._show_prompt()
        self._update_recent_prompt()
        self._update_transport()


class ReplayControlsDialog(QDialog):
    """Modeless playback controls for the existing live viewport."""

    def __init__(self, create_panel, parent):
        super().__init__(parent)
        self.setObjectName("recordingReplayControls")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.panel = create_panel(self)
        layout.addWidget(self.panel)
        self.panel.controls.back.clicked.connect(self.reject)
        self.finished.connect(self.panel.stop)
        self.retranslate()

    def retranslate(self):
        self.setWindowTitle(versioned_window_title(L("录制回放", "Recording playback")))
        self.panel.retranslate()


class ReplayDialog(QDialog):
    """Window host for offline playback or playback from the startup selector."""

    def __init__(self, create_view, create_panel, parent=None):
        super().__init__(parent)
        self.setObjectName("recordingReplay")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.viewport, self._controller = create_view(self)
        layout.addWidget(self.viewport, 1)
        self.panel = create_panel(self)
        layout.addWidget(self.panel)
        self.panel.frame_ready.connect(self._set_frame)
        self.finished.connect(self.panel.stop)
        self.finished.connect(self._end_replay)
        self.retranslate()
        self.resize(*initial_widescreen_size(self.screen(), 1280))

    def retranslate(self):
        self.setWindowTitle(versioned_window_title(L("录制回放", "Recording playback")))
        self.panel.retranslate()

    def _set_frame(self, frame):
        self._controller.present_recorded_frame(self.panel._recording, frame)

    def _end_replay(self):
        self._controller.end_replay()
