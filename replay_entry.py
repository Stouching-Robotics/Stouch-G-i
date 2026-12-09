"""Entry point for the replay-only executable (no torch/manotorch).

Open the Qt player without arguments, or use ``--play [RECORDING]`` to
load a recording directly. Parquet input without a flag renders an MP4.

This file deliberately re-implements the replay dispatch independently of
``main.py`` because importing ``main`` would statically pull
in ``gui.live_3d_bimanual_auto`` and therefore torch.
"""

from __future__ import annotations

import multiprocessing
import sys


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    args = list(sys.argv[1:] if argv is None else argv)
    from gui.replay_launcher import dispatch
    return dispatch(args)


if __name__ == "__main__":
    from common.frozen_console import run_windowed

    raise SystemExit(run_windowed(main, "stouch_replay"))
