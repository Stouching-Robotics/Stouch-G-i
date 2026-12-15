"""Automatic mesh renderer for live view and replay. Headless callers use CPU."""
import os

import numpy as np
from PySide6.QtCore import QThread, Qt, QPoint
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPainter, QPolygon

from gui.calibration_render_backend import CalibrationRenderBackend


def _create():
    from gui.mesh_gl import MeshRenderer
    return MeshRenderer()


def _backend(app):
    backend = getattr(app, "_stouch_mesh_backend", None)
    if backend is None:
        backend = CalibrationRenderBackend(os.getenv("STOUCH_RENDERER", "auto"), factory=_create)
        app.aboutToQuit.connect(backend.close)
        app._stouch_mesh_backend = backend
    return backend


def draw_mesh(canvas, triangles, depths, colors):
    app = QGuiApplication.instance()
    if isinstance(app, QGuiApplication) and app.thread() == QThread.currentThread():
        backend = _backend(app)
        if backend.active != "software":
            # Round up to reuse framebuffer sizes during small changes in pose.
            height, width = canvas.shape[:2]
            x, y = np.maximum(triangles.min(axis=(0, 1)), 0).tolist()
            right, bottom = triangles.max(axis=(0, 1)).tolist()
            if x >= width or y >= height or right < 0 or bottom < 0:
                return
            w = min(width, ((right - x) // 128 + 1) * 128)
            h = min(height, ((bottom - y) // 128 + 1) * 128)
            x, y = min(x, width - w), min(y, height - h)
            image = backend.render(triangles - (x, y), depths, colors, w, h)
            if image is not None:
                rgba = image.convertToFormat(QImage.Format.Format_RGBA8888)
                pixels = np.frombuffer(rgba.constBits(), np.uint8).reshape(h, w, 4)
                np.copyto(canvas[y:y+h, x:x+w], pixels[..., 2::-1],
                          where=pixels[..., 3:] != 0)
                return
    _draw_cpu(canvas, triangles, depths, colors)


def _draw_cpu(canvas, triangles, depths, colors):
    # A single painter per hand avoids allocating thousands of image wrappers.
    data = np.ascontiguousarray(canvas)
    h, w = data.shape[:2]
    image = QImage(data.data, w, h, data.strides[0], QImage.Format.Format_BGR888)
    painter = QPainter(image)
    try:
        painter.setPen(Qt.PenStyle.NoPen)
        order = np.argsort(depths.mean(axis=1))[::-1]
        for tri, rgb in zip(triangles[order].tolist(), colors[order, ::-1].tolist()):
            painter.setBrush(QColor(*rgb))
            painter.drawConvexPolygon(QPolygon([QPoint(*point) for point in tri]))
    finally:
        painter.end()
    if data is not canvas:
        canvas[:] = data
