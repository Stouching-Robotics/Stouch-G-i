"""Qt raster primitives shared by the viewers, tactile panels and replay."""
from pathlib import Path
import numpy as np

from gui.qt_draw import (
    FONT_HERSHEY_PLAIN, FONT_HERSHEY_SIMPLEX, LINE_8, LINE_AA,
    arrowedLine, circle, fillConvexPoly, getTextSize, line, polylines,
    putText, rectangle,
)
from gui.qt_pixels import (
    CHAIN_APPROX_SIMPLE, COLORMAP_VIRIDIS, IMREAD_COLOR, INTER_AREA, INTER_LINEAR,
    INTER_NEAREST, RETR_LIST, addWeighted, applyColorMap, bitwise_or, boundingRect,
    copyTo, dilate, erode, findContours, imdecode, imwrite, resize,
)

# Preserve mouse codes consumed by the live and replay controllers.
EVENT_MOUSEMOVE = 0
EVENT_LBUTTONDOWN = 1
EVENT_RBUTTONDOWN = 2
EVENT_MBUTTONDOWN = 3
EVENT_LBUTTONUP = 4
EVENT_RBUTTONUP = 5
EVENT_MBUTTONUP = 6
EVENT_MOUSEWHEEL = 10
EVENT_FLAG_LBUTTON = 1
EVENT_FLAG_RBUTTON = 2
EVENT_FLAG_MBUTTON = 4


def imread(path):
    return imdecode(np.frombuffer(Path(path).read_bytes(), np.uint8), IMREAD_COLOR)
