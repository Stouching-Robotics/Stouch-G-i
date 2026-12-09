"""Qt player and MP4 export launcher for recorded glove data."""

from __future__ import annotations

import os
import re
import sys
import threading
import traceback
from datetime import datetime
from functools import partial
from pathlib import Path


def _sdk_root(start):
    for parent in [start, *start.parents]:
        if (parent / "algorithm").is_dir():
            return parent
    raise RuntimeError("cannot locate SDK root")


# Direct execution (python gui/replay_launcher.py) puts the script's own
# directory on sys.path instead of the project root; fix that before the
# ``gui`` imports below.
if getattr(sys, "frozen", False):
    BUNDLE_ROOT = Path(sys._MEIPASS)
    PROJECT_ROOT = Path(sys.executable).resolve().parent
else:
    BUNDLE_ROOT = PROJECT_ROOT = _sdk_root(Path(__file__).resolve().parent)
if str(BUNDLE_ROOT) not in sys.path:
    sys.path.insert(0, str(BUNDLE_ROOT))

from PySide6.QtCore import QObject, Signal  # noqa: E402
from PySide6.QtWidgets import QDialog  # noqa: E402

from common.i18n import L  # noqa: E402
from gui import versioned_window_title  # noqa: E402
from gui.rendering.replay import main as replay_main, playback_metadata  # noqa: E402

_VIDEO_RE = re.compile(r"^Video: (.+?) \(\d+ frames at ")
_CHUNK_RE = re.compile(r"chunk-\d+\.parquet", re.IGNORECASE)
_active_export_dialog = None


def _default_data_root() -> Path:
    # PROJECT_ROOT is the exe directory when frozen and the SDK root otherwise;
    # recordings live under <root>/data in both cases.
    return PROJECT_ROOT / "data"


def discover_sessions(data_root: Path, *, max_depth: int = 2) -> list[dict]:
    """Find Parquet files in data and up to two levels of subdirectories."""
    root = Path(data_root)
    found: list[dict] = []
    pending = [(root, 0)]
    while pending:
        folder, depth = pending.pop()
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    try:
                        if depth < max_depth and entry.is_dir(follow_symlinks=False):
                            pending.append((Path(entry.path), depth + 1))
                        if (not entry.name.lower().endswith(".parquet")
                                or not entry.is_file(follow_symlinks=False)):
                            continue
                        mtime = entry.stat(follow_symlinks=False).st_mtime
                    except OSError:
                        continue
                    parquet = Path(entry.path)
                    rel = parquet.relative_to(root)
                    try:
                        ts_label = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S")
                    except (OSError, ValueError, OverflowError):
                        ts_label = "?"
                    found.append({"parquet": parquet, "folder": folder, "mtime": mtime,
                                  "label": f"{rel}    [{ts_label}]"})
        except OSError:
            continue
    found.sort(key=lambda session: session["mtime"], reverse=True)
    return found


def _recent_recordings(root: Path) -> list[tuple[str, Path]]:
    declarations = {}
    recent = []
    seen = set()
    for entry in discover_sessions(root):
        folder, parquet = entry["folder"], entry["parquet"]
        if folder not in declarations:
            declarations[folder] = playback_metadata(folder).get("parquet_file")
        declared = declarations[folder]
        numbered = _CHUNK_RE.fullmatch(parquet.name) is not None
        declared_chunk = isinstance(declared, str) and _CHUNK_RE.fullmatch(declared)
        session = parquet.name == declared or (numbered and (declared is None or declared_chunk))
        path = folder if session else parquet
        if path not in seen:
            seen.add(path)
            label = path.name if path == root else str(path.relative_to(root))
            recent.append((label, path))
    return recent


class _Bridge(QObject):
    """Signal relay living in the GUI thread (parented to the dialog).

    The render itself runs in a plain Python thread (no QThread): emitting
    these signals from there is delivered queued to the GUI thread, and there
    is no QThread object whose teardown can crash a frozen exe.
    """

    _log = Signal(str)
    _done = Signal(int)  # exit code (0 = success)


class _Capture:
    """Plain holder for the render's stdout lines (kept off the bridge so the
    bridge's lifetime stays entirely Qt-managed)."""

    def __init__(self):
        self.lines: list[str] = []


def _video_path(lines: list[str]) -> str | None:
    """Output path printed by replay on success (last ``Video:`` line)."""
    for line in reversed(lines):
        match = _VIDEO_RE.search(line.strip())
        if match:
            return match.group(1)
    return None


def _render_in_thread(bridge: _Bridge, argv: list[str],
                      capture: _Capture) -> None:
    """Route this render's messages to its own dialog."""
    def report(message: str) -> None:
        capture.lines.append(message)
        try:
            bridge._log.emit(message)
        except RuntimeError:
            pass  # Qt is shutting down.

    try:
        code = int(replay_main(argv, report=report) or 0)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else int(exc.code is not None)
        if isinstance(exc.code, str):
            report(exc.code)
    except Exception:
        report(traceback.format_exc())
        code = 1
    try:
        bridge._done.emit(code)
    except RuntimeError:
        pass  # dialog closed mid-render


def _create_replay_panel(parent, *, data_root: Path | None = None,
                         can_return=False, allow_export=False):
    from gui.replay_player import ReplayPanel

    root = Path(data_root) if data_root is not None else _default_data_root()

    def open_exporter(player):
        run_export(root, parent=player)

    return ReplayPanel(
        root, partial(_recent_recordings, root), parent,
        export_mp4=open_exporter if allow_export else None, can_return=can_return)


def create_replay_controls_dialog(parent):
    from gui.replay_player import ReplayControlsDialog

    return ReplayControlsDialog(partial(_create_replay_panel, can_return=True), parent)


def show_player(parent=None, *, data_root: Path | None = None, source: Path | None = None):
    """Open the shared replay panel in a window from the startup or CLI entry."""
    from gui.replay_player import ReplayDialog

    dialog = getattr(parent, "_recording_replay", None) if parent is not None else None
    if dialog is None:
        from gui.offline_replay_view import create_offline_replay_view

        create_panel = partial(_create_replay_panel, data_root=data_root, allow_export=parent is None)
        dialog = ReplayDialog(create_offline_replay_view, create_panel, parent)
        if parent is not None:
            # The selector may reopen its child before leaving the modal loop.
            parent._recording_replay = dialog
    already_visible = dialog.isVisible()
    dialog.show()
    dialog.raise_()
    dialog.activateWindow()
    if source is not None or not already_visible:
        dialog.panel.activate(source)
    return dialog


def run(data_root: Path | None = None, *, source: Path | None = None) -> int:
    """Run playback as a standalone GUI."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    dialog = show_player(data_root=data_root, source=source)
    dialog.exec()
    return 0


def dispatch(argv: list[str]) -> int:
    if not argv or argv[0] == "--play":
        if len(argv) > 2:
            raise SystemExit("Usage: replay --play [PARQUET_OR_SESSION]")
        return run(source=Path(argv[1]) if len(argv) == 2 else None)
    if argv == ["--export"]:
        return run_export()
    return int(replay_main(argv) or 0)


class _ExportDialog(QDialog):
    rendering = False

    def reject(self):
        if not self.rendering:
            super().reject()

    def closeEvent(self, event):
        if self.rendering:
            event.ignore()
        else:
            super().closeEvent(event)


def run_export(data_root: Path | None = None, *, parent=None) -> int:
    """Open the existing GUI for exporting an MP4."""
    global _active_export_dialog
    if _active_export_dialog is not None:
        _active_export_dialog.raise_()
        _active_export_dialog.activateWindow()
        return 0
    from PySide6.QtWidgets import (
        QApplication, QComboBox, QFileDialog, QGridLayout,
        QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPlainTextEdit,
        QPushButton, QVBoxLayout)

    root = Path(data_root) if data_root is not None else _default_data_root()
    app = QApplication.instance() or QApplication([])

    dialog = _ExportDialog(parent)
    dialog.setWindowTitle(versioned_window_title(
        L("Glove Replay 回放渲染", "Glove Replay MP4 Export")))
    # The log already absorbs spare space; permit a standard laptop window and
    # let the layouts reflow instead of placing the lower action/status area
    # outside the visible work area.
    dialog.setMinimumSize(640, 480)

    layout = QVBoxLayout(dialog)
    intro = QLabel(L("选择录制会话,点击“开始渲染”生成 MP4 视频。", "Select a recording and click Start rendering to create an MP4 video."))
    layout.addWidget(intro)
    folder_label = QLabel(L("数据目录: {path}", "Data directory: {path}").format(path=root.resolve()))
    folder_label.setWordWrap(True)
    folder_label.setStyleSheet("color: rgb(120,120,120)")
    layout.addWidget(folder_label)

    sessions = discover_sessions(root)

    # --- session picker: combo (discovered sessions) + browse (any parquet) ---
    pick_row = QHBoxLayout()
    combo = QComboBox()
    for session in sessions:
        combo.addItem(session["label"], session)
    combo.setEnabled(bool(sessions))
    pick_row.addWidget(combo, 1)
    browse_button = QPushButton(L("浏览…", "Browse…"))
    pick_row.addWidget(browse_button)
    layout.addLayout(pick_row)
    if not sessions:
        hint = QLabel(L("未在该目录下找到录制数据,请用“浏览…”选择 Parquet 文件。", "No recordings found here. Use Browse to select a Parquet file."))
        hint.setStyleSheet("color: rgb(240,150,40)")
        layout.addWidget(hint)

    picked_path: Path | None = None
    picked_label = QLabel(L("自定义文件: (未选择)", "Custom file: (none selected)"))
    picked_label.setStyleSheet("color: rgb(120,120,120)")
    layout.addWidget(picked_label)

    # --- options ---
    options = QGridLayout()
    options.addWidget(QLabel(L("视角", "View")), 0, 0)
    view_combo = QComboBox()
    view_combo.addItem(L("自动(跟随录制)", "Auto (use recording)"), None)
    view_combo.addItem(L("静态", "Static"), "static")
    view_combo.addItem(L("旋转", "Rotating"), "rotating")
    options.addWidget(view_combo, 0, 1)
    options.addWidget(QLabel(L("帧率", "Frame rate")), 1, 0)
    fps_edit = QLineEdit()
    fps_edit.setPlaceholderText(L("默认(跟随录制)", "Default (use recording)"))
    options.addWidget(fps_edit, 1, 1)
    options.addWidget(QLabel(L("输出 MP4", "Output MP4")), 2, 0)
    out_edit = QLineEdit()
    out_edit.setPlaceholderText(L("默认: 录制文件旁的 preview.mp4", "Default: preview.mp4 beside the recording"))
    options.addWidget(out_edit, 2, 1)
    out_browse = QPushButton(L("浏览…", "Browse…"))
    options.addWidget(out_browse, 2, 2)
    layout.addLayout(options)

    # --- actions ---
    actions = QHBoxLayout()
    start_button = QPushButton(L("开始渲染", "Start rendering"))
    start_button.setDefault(True)
    actions.addWidget(start_button)
    actions.addStretch(1)
    open_folder_button = QPushButton(L("打开输出文件夹", "Open output folder"))
    open_folder_button.setEnabled(False)
    play_button = QPushButton(L("播放视频", "Play video"))
    play_button.setEnabled(False)
    actions.addWidget(open_folder_button)
    actions.addWidget(play_button)
    layout.addLayout(actions)

    log = QPlainTextEdit()
    log.setReadOnly(True)
    log.setMaximumBlockCount(5000)
    layout.addWidget(log, 1)

    status = QLabel(L("就绪", "Ready"))
    layout.addWidget(status)

    running: list = []  # [_Bridge, _Capture] of the in-flight render, if any
    video_path: str | None = None  # last successful output, for the two buttons

    def current_parquet() -> Path | None:
        if picked_path is not None:
            return picked_path
        data = combo.currentData()
        return data["parquet"] if data else None

    def append_log(line: str) -> None:
        log.appendPlainText(line)

    def finish_render(code: int) -> None:
        nonlocal video_path
        capture = running[1] if running else None
        running.clear()
        dialog.rendering = False
        start_button.setEnabled(True)
        if code == 0 and capture is not None:
            video_path = _video_path(capture.lines)
            if video_path:
                status.setText(L("完成 ✓ 输出: {path}", "Completed ✓ Output: {path}").format(path=video_path))
                status.setStyleSheet("color: rgb(40,210,80)")
                open_folder_button.setEnabled(True)
                play_button.setEnabled(True)
                return
        video_path = None
        status.setText(L("渲染失败,详见上方日志", "Rendering failed; see the log above"))
        status.setStyleSheet("color: rgb(235,70,70)")

    def open_output_folder() -> None:
        if video_path:
            os.startfile(str(Path(video_path).parent))

    def play_video() -> None:
        if video_path:
            os.startfile(video_path)

    def start_render() -> None:
        if dialog.rendering:
            return
        parquet = current_parquet()
        if parquet is None:
            QMessageBox.warning(dialog, L("未选择数据", "No recording selected"),
                                L("请先从列表选择会话,或点击“浏览…”选择 Parquet 文件。",
                                  "Select a recording from the list or browse for a Parquet file."))
            return
        if not parquet.is_file():
            QMessageBox.warning(dialog, L("文件不存在", "File not found"),
                                L("找不到文件:\n{path}", "File not found:\n{path}").format(path=parquet))
            return
        argv = [str(parquet)]
        view = view_combo.currentData()
        if view:
            argv += ["--view", view]
        fps = fps_edit.text().strip()
        if fps:
            argv += ["--fps", fps]
        out = out_edit.text().strip()
        if out:
            argv += ["--out", out]

        log.clear()
        status.setText(L("渲染中…", "Rendering…"))
        status.setStyleSheet("")
        start_button.setEnabled(False)
        open_folder_button.setEnabled(False)
        play_button.setEnabled(False)

        bridge = _Bridge(dialog)
        bridge._log.connect(append_log)
        bridge._done.connect(finish_render)
        capture = _Capture()
        running[:] = [bridge, capture]
        dialog.rendering = True
        try:
            threading.Thread(
                target=_render_in_thread, args=(bridge, argv, capture),
                daemon=True).start()
        except RuntimeError as exc:
            append_log(str(exc))
            finish_render(1)

    def pick_file() -> None:
        nonlocal picked_path
        chosen, _ = QFileDialog.getOpenFileName(
            dialog, L("选择录制 Parquet", "Select a Parquet recording"), str(root), "Parquet (*.parquet)")
        if not chosen:
            return
        picked_path = Path(chosen)
        picked_label.setText(L("自定义文件: {path}", "Custom file: {path}").format(path=picked_path))
        picked_label.setStyleSheet("color: rgb(40,210,80)")

    def pick_output() -> None:
        chosen, _ = QFileDialog.getSaveFileName(
            dialog, L("输出 MP4", "Output MP4"), str(root / "preview.mp4"), "MP4 (*.mp4)")
        if chosen:
            out_edit.setText(chosen)

    start_button.clicked.connect(start_render)
    browse_button.clicked.connect(pick_file)
    out_browse.clicked.connect(pick_output)
    open_folder_button.clicked.connect(open_output_folder)
    play_button.clicked.connect(play_video)

    _active_export_dialog = dialog
    try:
        dialog.exec()
    finally:
        _active_export_dialog = None
    return 0


if __name__ == "__main__":
    raise SystemExit(dispatch(sys.argv[1:]))
