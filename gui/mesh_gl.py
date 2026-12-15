"""Rasterize the visible MANO triangles in one depth-tested GPU draw."""
import numpy as np

from gui.calibration_gl_renderer import OffscreenRenderer


class MeshRenderer(OffscreenRenderer):
    vertex_shader = """#version 120
attribute vec3 position;
attribute vec3 color;
varying vec3 rgb;
void main() {
    gl_Position = vec4(position, 1.0);
    rgb = color;
}
"""
    fragment_shader = """#version 120
varying vec3 rgb;
void main() { gl_FragColor = vec4(rgb, 1.0); }
"""

    def __init__(self):
        super().__init__(samples=0)

    def _draw(self, triangles, depths, colors, width, height):
        data = np.empty((*depths.shape, 6), dtype=np.float32)
        data[..., :2] = triangles
        data[..., :2] *= (2.0 / width, -2.0 / height)
        data[..., :2] += (-1., 1.)
        low = depths.min()
        data[..., 2] = (depths - low) * (1.9 / max(float(np.ptp(depths)), 1e-9)) - .95
        data[..., 3:] = colors[:, None, ::-1] / 255.
        if not self._buffer.bind():
            raise RuntimeError("Mesh buffer bind failed")
        self._buffer.allocate(data.tobytes(), data.nbytes)
        for name, offset in (("position", 0), ("color", 12)):
            location = self._program.attributeLocation(name)
            self._program.enableAttributeArray(location)
            self._program.setAttributeBuffer(location, 0x1406, offset, 3, 24)
        self._gl.glDrawArrays(0x0004, 0, len(data) * 3)
