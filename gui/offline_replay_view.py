"""Offline replay host for the same interactive canvas used by the glove GUI."""

from dataclasses import replace

import numpy as np
from PySide6.QtCore import QTimer

from common.i18n import L
from gui.live_3d import Live3DViewer, LiveViewState, PROJECT_ROOT, hand_display_basis


class _OfflineReplayViewer(Live3DViewer):
    _standalone_replay = True

    def __init__(self, parent):
        self._recording = None
        view = LiveViewState(PROJECT_ROOT / "config" / "view_config_3d_bimanual.json")
        super().__init__(view, np.full((2, 21, 3), np.nan, dtype=np.float32),
                         L("录制回放", "Recording playback"), canvas_parent=parent,
                         show_title_in_canvas=False,
                         show_tactile_toggle=False)
        self._timer = QTimer(self._qcanvas, interval=16)
        self._timer.timeout.connect(self._refresh)

    def _hud_lines(self):
        return []

    def _refresh(self):
        if not self.tick(process_events=False):
            self._qcanvas.window().close()

    def _grid_basis(self):
        return self._recording._grid_basis if self._recording is not None else None

    def present_recorded_frame(self, recording, frame):
        if recording is not self._recording:
            self._recording = recording
            self._initial_view = recording.initial_view
            self._view_control_reset()
        if recording._place is not None:
            # Apply the saved hand placement equally to joints and the optional
            # surface. Mouse camera and model rotations remain interactive.
            placed = recording._place(frame.joints_m)
            meshes = dict(frame.mesh_vertices_m)
            for i, side in enumerate(("left", "right")):
                mesh = meshes.get(side)
                if mesh is not None:
                    raw = frame.joints_m[i]
                    target = placed[i]
                    rotation = hand_display_basis(target) @ hand_display_basis(raw).T
                    meshes[side] = (mesh - raw[0]) @ rotation.T + target[0]
            frame = replace(frame, joints_m=placed, mesh_vertices_m=meshes)
        self.set_replay_frame(frame, metadata=getattr(recording, "metadata", None))

    def set_replay_frame(self, frame, *, metadata=None):
        super().set_replay_frame(frame, metadata=metadata)
        self.exit_requested = False
        if not self._timer.isActive():
            self._timer.start()

    def end_replay(self):
        self._timer.stop()
        self._recording = None
        super().end_replay()
        if self._redraw_requested:
            self.tick(process_events=False)


def create_offline_replay_view(parent):
    viewer = _OfflineReplayViewer(parent)
    return viewer._qcanvas, viewer
