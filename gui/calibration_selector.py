"""Qt startup selector for left and right HAND2mm wearing calibration files."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sys

from gui import versioned_window_title
from common.calibration_root import ROOT_METHOD_SIMPLIFIED
from common.calibration_validation import is_return_open_skipped
from common.errors import CalibrationCompatibilityError
from common.i18n import L
from gui.calibration_bindings import load_calibration_bindings, remembered_calibration

def _sdk_root(start):
    for parent in [start, *start.parents]:
        if (parent / "algorithm").is_dir():
            return parent
    raise RuntimeError("cannot locate SDK root")

if getattr(sys, "frozen", False):
    PROJECT_ROOT = Path(sys.executable).resolve().parent
else:
    PROJECT_ROOT = _sdk_root(Path(__file__).resolve().parent)
DEFAULT_CALIBRATION_DIR = PROJECT_ROOT / "calibration"


def discover_calibration_files(
        directory: Path, side: str, *, catalog=None, usable_only: bool = False) -> list[Path]:
    """List normal calibrations first, then experiments; optionally check the solver."""
    if usable_only:
        from sdk.calibration import CalibrationProfileCatalog, resolve_calibration_profile
        if catalog is None:
            catalog = CalibrationProfileCatalog()
    folder = Path(directory).expanduser().resolve()
    if not folder.is_dir():
        raise RuntimeError(f"Calibration directory does not exist: {folder}")
    matches = []
    experiments = []
    for path in [*folder.glob("*.json"), *(folder / "experiments").glob("*.json")]:
        try:
            payload = (catalog.read(path) if catalog is not None else
                       json.loads(path.read_text(encoding="utf-8-sig")))
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        saved_side = str(payload.get("side") or "right").lower()
        if saved_side != side or not isinstance(payload.get("param_inst_calib"), dict):
            continue
        if payload.get("kinematics") in {"direct_fk", "fitted_direct_fk"}:
            continue
        if str(payload.get("tool") or "") in {
                "direct_fk_calibrate_cli", "hand_fk_fit_cli"}:
            continue
        if usable_only:
            try:
                selected = resolve_calibration_profile(path, side, catalog=catalog)
                catalog.validate(selected.path, side)
            except (OSError, ValueError, TypeError, CalibrationCompatibilityError):
                continue
        target = experiments if path.parent == folder / "experiments" else matches
        target.append(path.resolve())
    if folder / f"imu_calibration_{side}.json" in matches:
        legacy_names = {"imu_2d_calibration.json", "imu_calibration.json",
                        "imu_default_left.json", "imu_default_right.json",
                        "imu_calibration_left_default.json", "imu_calibration_right_default.json"}
        matches = [path for path in matches if path.name not in legacy_names]
    order = lambda path: (path.stat().st_mtime_ns, path.name)
    return (sorted(matches, key=order, reverse=True)
            + sorted(experiments, key=order, reverse=True))


def _label(path: Path, *, catalog=None) -> str:
    try:
        modified = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    except (OSError, ValueError, OverflowError):
        modified = "?"
    try:
        from sdk.calibration import resolve_calibration_profile
        read = catalog.read if catalog is not None else lambda p: json.loads(p.read_text(encoding='utf-8-sig'))
        payload = read(path)
        side = str(payload.get('side') or 'right').lower()
        resolution = (resolve_calibration_profile(path, side, catalog=catalog)
                      if catalog is not None else resolve_calibration_profile(path, side))
        state = resolution.status
        selected = read(resolution.path)
        selected_shape = selected.get('param_shape_calib')
        profile = (selected_shape.get('sensor_motion_refit') or {}) if isinstance(selected_shape, dict) else {}
        if not isinstance(profile, dict):
            raise ValueError('Invalid motion profile')
    except (OSError, ValueError, TypeError):
        state = 'invalid'
    prefix = {
        'embedded': L('[佩戴校正] ', '[Wearing corrected] '),
        'matched': L('[已有配套校正] ', '[Matching correction] '),
        'legacy': L('[旧标定兼容] ', '[Legacy compatible] '),
        'ambiguous': L('[多个配套校正] ', '[Multiple matching profiles] '),
        'gesture': '[EXPERIMENT] ',
        'invalid': L('[文件无效] ', '[Invalid file] '),
    }[state]
    if state in ('embedded', 'matched'):
        installation = selected.get('param_inst_calib')
        metadata = installation.get('metadata') if isinstance(installation, dict) else None
        from common.calibration_root import ROOT_METHOD_SIMPLIFIED
        if isinstance(metadata, dict) and metadata.get('root_method') == ROOT_METHOD_SIMPLIFIED:
            prefix += L('[简化标定] ', '[Simplified] ')
        if profile.get('calibration_policy') == 'installation-neutral-verified-v1':
            from common.calibration_validation import is_return_open_skipped
            quality = profile.get('quality')
            check = quality.get('return_open_validation') if isinstance(quality, dict) else None
            passed = isinstance(check, dict) and check.get('passed') is True
            skipped = is_return_open_skipped(check)
            prefix += (L('[平展已验收] ', '[Open pose verified] ') if passed else
                       L('[平展已跳过] ', '[Open verification skipped] ') if skipped else
                       L('[平展未验收] ', '[Open pose unverified] '))
        else:
            prefix += L('[旧版未验收] ', '[Legacy unverified] ')
    return f"{prefix}{path.name}    [{modified}]"


def _calibration_serial(path: Path, catalog) -> str:
    serial = catalog.read(path).get("usb_serial")
    return serial.strip() if isinstance(serial, str) else ""


def default_calibration_path(
        paths: list[Path], serial: str | None, catalog,
        preferred: Path | None = None) -> Path | None:
    """Prefer a matching device; legacy profiles without an ID remain usable."""
    device = (serial or "").strip().upper()
    if not device:
        return preferred if preferred in paths else next(iter(paths), None)
    ordered = [preferred, *(path for path in paths if path != preferred)] if preferred in paths else paths
    generic = None
    for path in ordered:
        recorded = _calibration_serial(path, catalog)
        if recorded.upper() == device:
            return path
        if not recorded and generic is None:
            generic = path
    return generic


def select_calibration_files(
        directory: Path = DEFAULT_CALIBRATION_DIR,
        sides: tuple[str, ...] = ("right",),
        title: str = "Select IMU Calibration",
        connected: dict[str, bool] | None = None,
        refresh_status=None,
        calibrate_button: bool = False,
        connection_notice: str | None = None,
        allow_pressure_only: bool = False,
        device_serials: dict[str, str] | None = None,
        binding_path: Path | None = None) -> dict[str, Path] | str | None:
    """Open a blocking startup selector; return None when the user cancels.

    ``sides`` lists the hands whose calibration JSON must be picked (the
    connected hands); ``connected`` optionally maps every hand to its USB
    connection state.  When ``connected`` is given, both the left and the
    right rows are always rendered — a missing glove's row stays visible with
    a red cross + ``NOT CONNECTED`` at the end, and connected hands get a
    green check.  Only currently-connected sides are collected on confirm.

    ``refresh_status`` (used together with ``connected``) is a callable that
    re-detects USB connection state on demand; when given, a ``Refresh``
    button appears and re-runs it, updating the ✓/✗ indicators, the combo
    enable states, and the Open button live. The optional pressure mode
    returns "pressure" without selecting any files. The caller can update the
    device serial mapping during refresh; saved bindings can point outside the
    scan directory.
    """
    normalized = tuple(str(side).lower() for side in sides)
    if not normalized or any(side not in ("left", "right") for side in normalized):
        raise ValueError("sides must contain left and/or right")
    if connected is not None:
        connection_status = {
            str(side).lower(): bool(status) for side, status in connected.items()
        }
        render_sides = ("left", "right")
    else:
        connection_status = {side: True for side in normalized}
        render_sides = normalized

    from sdk.calibration import CalibrationProfileCatalog
    serials = device_serials if device_serials is not None else {}

    def scan_options():
        catalog = CalibrationProfileCatalog()
        can_scan = Path(directory).expanduser().is_dir() or not allow_pressure_only
        bindings = load_calibration_bindings(binding_path) if binding_path is not None and serials else {}
        options, defaults = {}, {}
        for side in render_sides:
            serial = serials.get(side)
            paths = []
            preferred = None
            if connection_status.get(side):
                if can_scan:
                    paths = discover_calibration_files(directory, side, catalog=catalog,
                                                       usable_only=True)
                preferred = remembered_calibration(bindings, serial)
                if preferred is not None:
                    preferred = preferred.resolve()
                    if preferred not in paths:
                        try:
                            payload = catalog.read(preferred)
                            if (isinstance(payload, dict)
                                    and str(payload.get("side") or "right").lower() == side):
                                catalog.validate(preferred, side)
                                paths.insert(0, preferred)
                        except (OSError, ValueError, TypeError, CalibrationCompatibilityError):
                            pass
            options[side] = paths
            defaults[side] = default_calibration_path(paths, serial, catalog, preferred)
        return catalog, options, defaults

    catalog, options, defaults = scan_options()
    missing = [
        side for side in normalized
        if side in options and not options[side]
    ]
    # With a Calibrate button the dialog is also the entry point into the
    # calibration program, so an empty list is allowed (the user calibrates
    # instead of picking an existing file).  Without it, keep the original
    # "no JSON found" error for the plain file-picker callers.
    if missing and not (calibrate_button or allow_pressure_only):
        raise RuntimeError(
            f"No HAND2mm calibration JSON found for: {', '.join(missing)} "
            f"{Path(directory).resolve()}")

    # Lazy PySide6 import keeps module import time headless-safe.
    # Note: QFrame lives in QtWidgets (not QtGui) - a common PySide6 gotcha.
    from PySide6.QtWidgets import (
        QApplication, QCheckBox, QComboBox, QDialog, QFrame, QHBoxLayout, QLabel,
        QMessageBox, QPushButton, QVBoxLayout, QWidget)

    app = QApplication.instance() or QApplication([])

    dialog = QDialog()
    dialog.setWindowTitle(versioned_window_title(title))
    # The fields can shrink and their labels wrap, so avoid forcing a wide
    # desktop-only dialog on 1366px laptops or split-screen use.
    dialog.setMinimumWidth(520)

    root = QVBoxLayout(dialog)
    pressure_toggle = None
    pressure_hint = None
    if allow_pressure_only:
        pressure_toggle = QCheckBox(L("仅看压力", "Pressure only"))
        pressure_toggle.setObjectName("pressureOnlyToggle")
        root.addWidget(pressure_toggle)
        pressure_hint = QLabel(L(
            "打开压力窗口查看左右手的 ADC 和力值，无需佩戴标定。",
            "View ADC and force for either hand without wearing calibration."))
        pressure_hint.setWordWrap(True)
        root.addWidget(pressure_hint)

    calibration_panel = QWidget()
    normal = QVBoxLayout(calibration_panel)
    normal.setContentsMargins(0, 0, 0, 0)
    root.addWidget(calibration_panel)
    hint = L("请选择当前手套的 HAND2mm 佩戴标定。",
             "Select the HAND2mm calibration for the connected glove.")
    if calibrate_button:
        hint += L(" 若没有可选文件，请点击“标定 Calibrate”完成标定并保存。",
                  " If no file is listed, choose Calibrate, complete the calibration and save it.")
    intro = QLabel(hint)
    intro.setWordWrap(True)
    normal.addWidget(intro)
    if connection_notice:
        warning = QLabel(connection_notice)
        warning.setWordWrap(True)
        warning.setStyleSheet("color: rgb(235,165,75)")
        normal.addWidget(warning)
    folder_label = QLabel(f"Folder: {Path(directory).resolve()}")
    folder_label.setWordWrap(True)
    folder_label.setStyleSheet("color: rgb(120,120,120)")
    normal.addWidget(folder_label)
    separator = QFrame()
    separator.setFrameShape(QFrame.HLine)
    separator.setFrameShadow(QFrame.Sunken)
    normal.addWidget(separator)

    combos: dict[str, QComboBox] = {}
    status_labels: dict[str, QLabel] = {}

    def populate_combo(combo, side):
        paths = options[side]
        connected_now = bool(connection_status.get(side))
        combo.clear()
        placeholder = ""
        if connected_now:
            placeholder = (L("请选择标定文件", "Choose a calibration file") if paths
                           else L("缺少标定文件", "No calibration file"))
        combo.setPlaceholderText(placeholder)
        for path in paths:
            label = _label(path, catalog=catalog)
            recorded = _calibration_serial(path, catalog)
            if recorded:
                label += f"    [{recorded}]"
            combo.addItem(label, path)
        default = defaults[side]
        combo.setCurrentIndex(paths.index(default) if default is not None else -1)
        combo.setEnabled(connected_now and bool(paths))

    for side in render_sides:
        is_connected = bool(connection_status.get(side, False))
        side_name = "Left" if side == "left" else "Right"

        row = QHBoxLayout()
        name_label = QLabel(f"{side_name} JSON")
        name_label.setMinimumWidth(120)
        combo = QComboBox()
        populate_combo(combo, side)
        combos[side] = combo
        row.addWidget(name_label)
        row.addWidget(combo, 1)
        if connected is not None:
            status = QLabel("✓ connected" if is_connected else "✗ NOT CONNECTED")
            status.setStyleSheet(
                "color: rgb(40,210,80);" if is_connected else "color: rgb(235,70,70);")
            status_labels[side] = status
            row.addWidget(status)
        normal.addLayout(row)

    root.addSpacing(12)
    buttons = QHBoxLayout()
    refresh_button: QPushButton | None = None
    if connected is not None and callable(refresh_status):
        refresh_button = QPushButton("↻ Refresh")
        buttons.addWidget(refresh_button)
    if calibrate_button or allow_pressure_only:
        replay_button = QPushButton(L("录制回放", "Recording playback"))
        replay_button.setObjectName("openRecordingReplay")

        def open_replay():
            from gui.replay_launcher import show_player
            show_player(dialog)

        replay_button.clicked.connect(open_replay)
        buttons.addWidget(replay_button)
    buttons.addStretch(1)
    calibrate_btn: QPushButton | None = None
    if calibrate_button:
        calibrate_btn = QPushButton("标定 Calibrate")
        buttons.addWidget(calibrate_btn)
    open_button = QPushButton("Open Live Viewer")
    open_button.setDefault(True)
    cancel_button = QPushButton("Cancel")
    buttons.addWidget(open_button)
    buttons.addWidget(cancel_button)
    root.addLayout(buttons)

    result: dict[str, Path] | str | None = None
    collect_sides: list[str] = list(normalized)

    def pressure_mode() -> bool:
        return pressure_toggle is not None and pressure_toggle.isChecked()

    def update_actions() -> None:
        pressure = pressure_mode()
        calibration_panel.setVisible(not pressure)
        if pressure_hint is not None:
            pressure_hint.setVisible(pressure)
        for button in (refresh_button, calibrate_btn):
            if button is not None:
                button.setVisible(not pressure)
        open_button.setText(
            L("打开压力窗口", "Open Pressure Viewer") if pressure else "Open Live Viewer")
        open_button.setEnabled(pressure or (bool(collect_sides) and all(
            combos[side].currentIndex() >= 0 for side in collect_sides)))

    def do_refresh() -> None:
        nonlocal connection_status, collect_sides, catalog, options, defaults
        if not callable(refresh_status):
            return
        fresh = refresh_status()
        connection_status = {
            str(side).lower(): bool(status) for side, status in fresh.items()
        }
        catalog, options, defaults = scan_options()
        for side in render_sides:
            is_connected = bool(connection_status.get(side, False))
            paths = options[side]
            combo = combos[side]
            combo.blockSignals(True)
            populate_combo(combo, side)
            combo.blockSignals(False)
            if connected is not None:
                status = status_labels[side]
                if is_connected and paths:
                    status.setText("✓ connected")
                    status.setStyleSheet("color: rgb(40,210,80);")
                elif is_connected:
                    status.setText("✓ no JSON")
                    status.setStyleSheet("color: rgb(240,150,40);")
                else:
                    status.setText("✗ NOT CONNECTED")
                    status.setStyleSheet("color: rgb(235,70,70);")
        collect_sides = [side for side in render_sides if connection_status.get(side)]
        update_actions()

    def do_confirm() -> None:
        nonlocal result
        if pressure_mode():
            result = "pressure"
            dialog.accept()
            return
        collected: dict[str, Path] = {}
        for side in collect_sides:
            pick = combos[side].currentData()
            if pick is not None:
                collected[side] = Path(pick)
        if collected and len(collected) == len(collect_sides):
            mismatches = []
            for side, path in collected.items():
                serial = serials.get(side)
                recorded = _calibration_serial(path, catalog)
                if serial and recorded and serial.strip().upper() != recorded.upper():
                    mismatches.append(f"{path.name}: {recorded} → {serial}")
            if mismatches:
                buttons = QMessageBox.StandardButton
                answer = QMessageBox.question(
                    dialog, L("标定设备不匹配", "Calibration device mismatch"),
                    L("以下标定来自其他手套。确认本次仍要使用？",
                      "These calibrations were recorded with other gloves. Use them this time?")
                    + "\n\n" + "\n".join(mismatches), buttons.Yes | buttons.No, buttons.No)
                if answer != buttons.Yes:
                    return
            result = collected
            dialog.accept()

    def do_cancel() -> None:
        dialog.reject()

    def do_calibrate() -> None:
        nonlocal result
        result = "calibrate"
        dialog.accept()

    if pressure_toggle is not None:
        pressure_toggle.toggled.connect(update_actions)
    for combo in combos.values():
        combo.currentIndexChanged.connect(update_actions)
    if refresh_button is not None:
        refresh_button.clicked.connect(do_refresh)
    if calibrate_btn is not None:
        calibrate_btn.clicked.connect(do_calibrate)
    open_button.clicked.connect(do_confirm)
    cancel_button.clicked.connect(do_cancel)

    update_actions()
    dialog.exec()
    replay = getattr(dialog, "_recording_replay", None)
    if replay is not None:
        replay.close()
    return result
