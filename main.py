#!/usr/bin/env python3
"""Unified entry point for the Stouch HAND2mm glove toolkit.

Default (no arguments) opens the calibration-file selector for the adaptive
bimanual live-3D viewer, equivalent to the old ``stouch_glove.py`` shortcut::

    python main.py

Passing a known application name dispatches to that application, equivalent to
the old ``python -m apps.entrypoint <app>``::

    python main.py devices
    python main.py calibration
    python main.py replay --play data/.../session.json
    python main.py replay data/.../chunk-000.parquet

The pressure-fit writer is no longer part of this toolkit: it now lives in the
sibling ``pressure_fit/`` folder and runs as ``python main.py [csv]`` there.

Any other leading argument is forwarded to the live-3D viewer together with
``--select-calibration``.
"""

from __future__ import annotations

import importlib
import multiprocessing
import sys
from pathlib import Path

if not getattr(sys, "frozen", False):
    # Keep the bootloader's DLL search paths, including an 8.3 alias after relaunch.
    _ROOT = str(Path(__file__).resolve().parent)
    if _ROOT not in sys.path:
        sys.path.insert(0, _ROOT)


_APPLICATIONS = {
    "devices": ("gui.cli.glove_devices", "main"),
    "live_3d": ("gui.live_3d", "main"),
    "live_3d_bimanual": ("gui.live_3d_bimanual", "main"),
    "live_3d_bimanual_auto": ("gui.live_3d_bimanual_auto", "main"),
    "calibration": ("gui.imu_calibration_gui", "main"),
    "replay": ("gui.rendering.replay", "main"),
}


def run_application(name: str, argv: list[str] | None = None) -> int:
    if name not in _APPLICATIONS:
        raise ValueError(f"unknown application: {name}")
    args = list(argv or [])
    if name == "replay":
        from gui.replay_launcher import dispatch
        return dispatch(args)
    module_name, function_name = _APPLICATIONS[name]
    module = importlib.import_module(module_name)
    function = getattr(module, function_name)
    return int(function(args) or 0)


def main(argv: list[str] | None = None) -> int:
    # Required so multiprocessing children bootstrap correctly when the app is
    # packaged (PyInstaller); the child re-executes this file, so let it be
    # intercepted here before any GUI module is imported.
    multiprocessing.freeze_support()
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in _APPLICATIONS:
        return run_application(args[0], args[1:])
    # Default / forward-compat path: adaptive bimanual viewer with selector.
    from gui.live_3d_bimanual_auto import main as auto_main
    return auto_main(["--select-calibration", *args])


if __name__ == "__main__":
    from common.frozen_console import run_windowed

    raise SystemExit(run_windowed(main, "stouch_toolkit"))
