"""OpenCV-style CPU drawing on NumPy images using Qt's raster paint engine.

The canvas is modified in place. Colors are BGR (or BGRA) and coordinates are
local to the supplied view. Qt determines edge coverage and antialiasing.
"""
from contextlib import contextmanager
from functools import lru_cache
from math import ceil, floor, sqrt
from numbers import Real

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPolygonF, QTransform

LINE_8 = 8
LINE_AA = 16
FONT_HERSHEY_SIMPLEX = 0
FONT_HERSHEY_PLAIN = 1

__all__ = [
    "LINE_8", "LINE_AA", "FONT_HERSHEY_SIMPLEX", "FONT_HERSHEY_PLAIN",
    "line", "circle", "rectangle", "arrowedLine", "polylines", "putText",
    "getTextSize", "fillConvexPoly",
]

_GRAY = QImage.Format.Format_Grayscale8
_BGR = QImage.Format.Format_BGR888
_U8 = np.dtype(np.uint8)


def _unit(shift):
    if not 0 <= shift <= 16:
        raise ValueError("shift must be between 0 and 16")
    return 1 << shift


def _point(pt, unit):
    x, y = pt
    return QPointF(int(x) / unit + 0.5, int(y) / unit + 0.5)


def _polygon(points, unit):
    points = np.asarray(points).reshape(-1, 2)
    return QPolygonF([_point(pt, unit) for pt in points.tolist()])


def _color_values(color, channels):
    values = (color,) if isinstance(color, Real) else tuple(color)
    return (values[:channels] + (0,) * channels)[:channels]


def _u8(value):
    return max(0, min(255, round(float(value))))


@lru_cache(maxsize=512)
def _rgb_ink(red, green, blue):
    return QColor(_u8(red), _u8(green), _u8(blue))


def _qt_color(color, channels):
    if channels == 1:
        gray = _color_values(color, 1)[0]
        return _rgb_ink(gray, gray, gray)
    blue, green, red = _color_values(color, 3)
    return _rgb_ink(red, green, blue)


def _typed_color(color, img, channels):
    values = _color_values(color, channels)
    if img.dtype.kind in "iu":
        limits = np.iinfo(img.dtype)
        values = tuple(max(limits.min, min(limits.max, round(value))) for value in values)
    return np.asarray(values[0] if img.ndim == 2 else values, dtype=img.dtype)


@contextmanager
def _painter(img, color, line_type, bounds, margin):
    if img.ndim == 2:
        channels = 1
    elif img.ndim == 3 and img.shape[2] in (1, 3, 4):
        channels = img.shape[2]
    else:
        raise ValueError("expected a grayscale, BGR or BGRA NumPy image")
    if not img.flags.writeable:
        raise ValueError("image must be writable")

    height, width = img.shape[:2]
    if not width or not height:
        yield None, None
        return

    aa = line_type == LINE_AA and img.dtype == _U8
    native = img.dtype == _U8 and channels in (1, 3)
    roi = img
    x0 = y0 = 0
    if not native or not img.flags.c_contiguous:
        # Restrict copies and masks to the geometry's visible bounds. The ROI
        # can have arbitrary NumPy strides, including reversed axes.
        if callable(bounds):
            bounds = bounds()
        x0 = max(0, floor(bounds.left() - margin))
        y0 = max(0, floor(bounds.top() - margin))
        x1 = min(width, ceil(bounds.right() + margin))
        y1 = min(height, ceil(bounds.bottom() + margin))
        if x1 <= x0 or y1 <= y0:
            yield None, None
            return
        roi = img[y0:y1, x0:x1]

    if native:
        tile = np.ascontiguousarray(roi)
        fmt = _GRAY if channels == 1 else _BGR
        ink = _qt_color(color, channels)
    else:
        values = _typed_color(color, img, channels)
        tile = np.zeros(roi.shape[:2], dtype=np.uint8)
        fmt = _GRAY
        ink = QColor(255, 255, 255)

    tile_h, tile_w = tile.shape[:2]
    row_bytes = tile_w * (channels if native else 1)
    surface = QImage(tile.data, tile_w, tile_h, row_bytes, fmt)
    painter = QPainter(surface)
    try:
        if aa:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if x0 or y0:
            painter.translate(-x0, -y0)
        yield painter, ink
    finally:
        painter.end()

    if native:
        if tile is not roi:
            roi[...] = tile
    elif aa:
        # BGRA is four independent channels in cv2, even during AA.
        covered = tile != 0
        alpha = tile[covered][:, None].astype(np.uint16)
        dst = roi[covered].astype(np.uint16)
        roi[covered] = (dst * (255 - alpha) + values * alpha + 127) // 255
    else:
        roi[tile != 0] = values


def _pen(ink, thickness):
    # OpenCV expands strokes of width 2 or more by ceil(thickness / 2)
    # pixels on both sides of a pixel-centered path.
    width = 1 if thickness < 2 else 2 * ((thickness + 1) // 2) + 1
    return QPen(ink, width, Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)


def _draw_lines(img, segments, color, thickness, line_type):
    if thickness <= 0:
        raise ValueError("line thickness must be positive")

    def bounds():
        points = [point for segment in segments for point in (segment.p1(), segment.p2())]
        return QPolygonF(points).boundingRect()

    with _painter(img, color, line_type, bounds, thickness / 2 + 2) as (painter, ink):
        if painter is not None:
            painter.setPen(_pen(ink, thickness))
            if thickness == 1 and not painter.testRenderHint(QPainter.RenderHint.Antialiasing):
                # The aliased one-pixel line rasterizer takes integer pixel coordinates.
                painter.translate(-0.5, -0.5)
            painter.drawLines(segments)
    return img


def line(img, pt1, pt2, color, thickness=1, lineType=LINE_8, shift=0):
    unit = _unit(shift)
    segment = QLineF(_point(pt1, unit), _point(pt2, unit))
    return _draw_lines(img, [segment], color, thickness, lineType)


def circle(img, center, radius, color, thickness=1, lineType=LINE_8, shift=0):
    unit = _unit(shift)
    if radius < 0:
        raise ValueError("radius must be nonnegative")
    filled = thickness < 0
    if filled and shift == 0 and (lineType != LINE_AA or img.dtype != _U8):
        # Integer centers and radii on masks use a disk of pixel centers.
        x, y = map(int, center)
        h, w = img.shape[:2]
        x0, x1 = max(0, x - radius), min(w, x + radius + 1)
        y0, y1 = max(0, y - radius), min(h, y + radius + 1)
        if x0 < x1 and y0 < y1:
            dy, dx = np.ogrid[y0 - y:y1 - y, x0 - x:x1 - x]
            channels = 1 if img.ndim == 2 else img.shape[2]
            region = img[y0:y1, x0:x1]
            region[dx * dx + dy * dy <= radius * radius] = _typed_color(color, img, channels)
        return img

    center = _point(center, unit)
    radius = radius / unit
    if filled:
        radius += 0.5
    bounds = QRectF(center.x() - radius, center.y() - radius, 2 * radius, 2 * radius)
    with _painter(img, color, lineType, bounds, max(1, thickness) / 2 + 2) as (painter, ink):
        if painter is not None:
            if filled:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(ink)
                painter.drawEllipse(bounds)
            else:
                painter.setPen(_pen(ink, thickness))
                if radius:
                    painter.drawEllipse(bounds)
                else:
                    painter.drawPoint(center)
    return img


def rectangle(img, *args, **kwargs):
    """Draw with (pt1, pt2, color, ...) or (rec, color, ...)."""
    use_rect = "rec" in kwargs or (
        "pt1" not in kwargs and args and len(args[0]) == 4
    )
    names = (("rec", "color") if use_rect else ("pt1", "pt2", "color"))
    params = (*names, "thickness", "lineType", "shift")
    if len(args) > len(params):
        raise TypeError("too many positional arguments for rectangle")
    supplied = dict(zip(params, args))
    for name, value in kwargs.items():
        if name not in params or name in supplied:
            raise TypeError(f"invalid or duplicate rectangle argument: {name}")
        supplied[name] = value
    if not all(name in supplied for name in names):
        raise TypeError("rectangle requires two corner points or rec, plus color")

    thickness = supplied.get("thickness", 1)
    line_type = supplied.get("lineType", LINE_8)
    unit = _unit(supplied.get("shift", 0))
    if use_rect:
        x, y, width, height = supplied["rec"]
        if width <= 0 or height <= 0:
            return img
        pt1 = x, y
        pt2 = x + width - unit, y + height - unit
        if pt2[0] < x or pt2[1] < y:
            return img
    else:
        pt1, pt2 = supplied["pt1"], supplied["pt2"]

    p1, p2 = _point(pt1, unit), _point(pt2, unit)
    rect = QRectF(p1, p2).normalized()
    filled = thickness < 0
    if filled:
        rect.adjust(-0.5, -0.5, 0.5, 0.5)
    with _painter(img, supplied["color"], line_type, rect,
                  max(1, thickness) / 2 + 2) as (painter, ink):
        if painter is not None:
            if filled:
                painter.fillRect(rect, ink)
            else:
                painter.setPen(_pen(ink, thickness))
                if rect.isNull():
                    painter.drawPoint(rect.topLeft())
                elif rect.isEmpty():
                    painter.drawLine(rect.topLeft(), rect.bottomRight())
                else:
                    painter.drawRect(rect)
    return img


def arrowedLine(img, pt1, pt2, color, thickness=1, line_type=LINE_8, shift=0, tipLength=0.1):
    unit = _unit(shift)
    start, tip = _point(pt1, unit), _point(pt2, unit)
    dx, dy = int(pt1[0]) - int(pt2[0]), int(pt1[1]) - int(pt2[1])
    leg = tipLength / sqrt(2)
    head1 = _point((round(int(pt2[0]) + (dx - dy) * leg),
                    round(int(pt2[1]) + (dy + dx) * leg)), unit)
    head2 = _point((round(int(pt2[0]) + (dx + dy) * leg),
                    round(int(pt2[1]) + (dy - dx) * leg)), unit)
    segments = [QLineF(start, tip), QLineF(head1, tip), QLineF(head2, tip)]
    return _draw_lines(img, segments, color, thickness, line_type)


def polylines(img, pts, isClosed, color, thickness=1, lineType=LINE_8, shift=0):
    unit = _unit(shift)
    if thickness < 0:
        raise ValueError("polyline thickness must be nonnegative")
    contours = [_polygon(points, unit) for points in pts]
    contours = [contour for contour in contours if len(contour)]
    if not contours:
        return img
    bounds = contours[0].boundingRect()
    for contour in contours[1:]:
        rect = contour.boundingRect()
        bounds.setCoords(min(bounds.left(), rect.left()), min(bounds.top(), rect.top()),
                         max(bounds.right(), rect.right()), max(bounds.bottom(), rect.bottom()))

    with _painter(img, color, lineType, bounds, thickness / 2 + 2) as (painter, ink):
        if painter is not None:
            painter.setPen(_pen(ink, thickness))
            for contour in contours:
                if len(contour) == 1:
                    if isClosed:
                        painter.drawPoint(contour[0])
                elif isClosed:
                    painter.drawPolygon(contour)
                else:
                    painter.drawPolyline(contour)
    return img


def fillConvexPoly(img, points, color, lineType=LINE_8, shift=0):
    polygon = _polygon(points, _unit(shift))
    count = len(polygon)
    if not count:
        return img
    with _painter(img, color, lineType, polygon.boundingRect, 2) as (painter, ink):
        if painter is not None:
            painter.setPen(ink)
            if count == 1:
                painter.drawPoint(polygon[0])
            elif count == 2:
                painter.drawLine(polygon[0], polygon[1])
            else:
                painter.setBrush(ink)
                painter.drawConvexPolygon(polygon)
    return img


def _face(font_face):
    face = font_face & 15
    if face == FONT_HERSHEY_PLAIN:
        face |= font_face & 16
    if face not in _FONTS:
        raise ValueError("expected FONT_HERSHEY_SIMPLEX or FONT_HERSHEY_PLAIN")
    return face


def _text_codes(text):
    return text.encode("utf-8").split(b"\0", 1)[0].translate(_ASCII_FALLBACK)


@lru_cache(maxsize=1024)
def _text_size(codes, face, scale, thickness):
    baseline, cap_height, glyphs = _FONTS[face]
    width = sum(glyphs[code - 32][0] * scale for code in codes)
    return ((round(width + thickness),
             round((cap_height + baseline) * scale + (thickness + 1) // 2)),
            round(baseline * scale + thickness * 0.5))


def getTextSize(text, fontFace, fontScale, thickness):
    return _text_size(_text_codes(text), _face(fontFace), fontScale, thickness)


@lru_cache(maxsize=512)
def _text_path(codes, face):
    _, _, glyphs = _FONTS[face]
    path = QPainterPath()
    offset = 0
    for code in codes:
        advance, strokes = glyphs[code - 32]
        for stroke in strokes:
            x, y = stroke[0]
            path.moveTo(x + offset, y)
            for x, y in stroke[1:]:
                path.lineTo(x + offset, y)
        offset += advance
    return path


def putText(img, text, org, fontFace, fontScale, color, thickness=1,
            lineType=LINE_8, bottomLeftOrigin=False):
    codes = _text_codes(text)
    if not codes:
        return img
    path = _text_path(codes, _face(fontFace))
    if path.isEmpty():
        return img
    origin = _point(org, 1)
    scale = round(fontScale * 65536) / 65536
    transform = QTransform.fromTranslate(origin.x(), origin.y())
    transform.scale(scale, -scale if bottomLeftOrigin else scale)
    path = transform.map(path)
    with _painter(img, color, lineType, path.controlPointRect,
                  max(1, thickness) / 2 + 2) as (painter, ink):
        if painter is not None:
            painter.setPen(_pen(ink, thickness))
            painter.drawPath(path)
    return img


_ASCII_FALLBACK = bytes(code if 32 <= code < 127 else ord("?") for code in range(256))


def _decode_glyphs(table, baseline):
    origin = ord("R")
    for glyph in table:
        left, right = map(ord, glyph[:2])
        strokes = []
        for stroke in glyph[2:].split():
            xy = map(ord, stroke)
            strokes.append(tuple((x - left, y - origin - baseline) for x, y in zip(xy, xy)))
        yield right - left, tuple(strokes)


# Printable ASCII stroke data selected from OpenCV 4.10.0 (Hershey fonts).
# Source: https://github.com/opencv/opencv/blob/4.10.0/modules/imgproc/src/hershey_fonts.cpp
#                           License Agreement
#                For Open Source Computer Vision Library
#
# Copyright (C) 2000-2008, Intel Corporation, all rights reserved.
# Copyright (C) 2009, Willow Garage Inc., all rights reserved.
# Third party copyrights are property of their respective owners.
#
# Redistribution and use in source and binary forms, with or without modification,
# are permitted provided that the following conditions are met:
#
#   * Redistribution's of source code must retain the above copyright notice,
#     this list of conditions and the following disclaimer.
#
#   * Redistribution's in binary form must reproduce the above copyright notice,
#     this list of conditions and the following disclaimer in the documentation
#     and/or other materials provided with the distribution.
#
#   * The name of the copyright holders may not be used to endorse or promote products
#     derived from this software without specific prior written permission.
#
# This software is provided by the copyright holders and contributors "as is" and
# any express or implied warranties, including, but not limited to, the implied
# warranties of merchantability and fitness for a particular purpose are disclaimed.
# In no event shall the Intel Corporation or contributors be liable for any direct,
# indirect, incidental, special, exemplary, or consequential damages
# (including, but not limited to, procurement of substitute goods or services;
# loss of use, data, or profits; or business interruption) however caused
# and on any theory of liability, whether in contract, strict liability,
# or tort (including negligence or otherwise) arising in any way out of
# the use of this software, even if advised of the possibility of such damage.

_SIMPLEX = (
    "JZ", "MWRFRT RYQZR[SZRY", "JZNFNM VFVM",
    "G]OFOb UFUb JQZQ JWZW", "H\\PBP_ TBT_ YIWGTFPFMGKIKKLMMNOOUQWRXSYUYXWZT[P[MZKX", "F^[FYGVHSHPGNFLFJGIIIKKMMMOLPJPHNF [FI[ YTWTUUTWTYV[X[ZZ[X[VYT",
    "E_\\O\\N[MZMYNXPVUTXRZP[L[JZIYHWHUISJRQNRMSKSIRGPFNGMIMKNNPQUXWZY[[[\\Z\\Y", "NVRFRM", "KYVBTDRGPKOPOTPYR]T`Vb",
    "KYNBPDRGTKUPUTTYR]P`Nb", "JZRLRX MOWU WOMU", "E_RIR[ IR[R",
    "MWSZR[QZRYSZS\\R^Q_", "E_IR[R", "MWRYQZR[SZRY",
    "G][BIb", "H\\QFNGLJKOKRLWNZQ[S[VZXWYRYOXJVGSFQF", "H\\NJPISFS[",
    "H\\LKLJMHNGPFTFVGWHXJXLWNUQK[Y[", "H\\MFXFRNUNWOXPYSYUXXVZS[P[MZLYKW", "H\\UFKTZT UFU[",
    "H\\WFMFLOMNPMSMVNXPYSYUXXVZS[P[MZLYKW", "H\\XIWGTFRFOGMJLOLTMXOZR[S[VZXXYUYTXQVOSNRNOOMQLT", "H\\YFO[ KFYF",
    "H\\PFMGLILKMMONSOVPXRYTYWXYWZT[P[MZLYKWKTLRNPQOUNWMXKXIWGTFPF", "H\\XMWPURRSQSNRLPKMKLLINGQFRFUGWIXMXRWWUZR[P[MZLX", "MWRMQNROSNRM RYQZR[SZRY",
    "MWRMQNROSNRM SZR[QZRYSZS\\R^Q_", "F^ZIJRZ[", "E_IO[O IU[U",
    "F^JIZRJ[", "I[LKLJMHNGPFTFVGWHXJXLWNVORQRT RYQZR[SZRY", "DaWNVLTKQKOLNMMOMRNTOUQVTVVUWS WKWSXUYV[V\\U]S]O\\L[JYHWGTFQFNGLHJJILHOHRIUJWLYNZQ[T[WZYY",
    "I[RFJ[ RFZ[ MTWT", "G\\KFK[ KFTFWGXHYJYLXNWOTP KPTPWQXRYTYWXYWZT[K[", "H]ZKYIWGUFQFOGMILKKNKSLVMXOZQ[U[WZYXZV",
    "G\\KFK[ KFRFUGWIXKYNYSXVWXUZR[K[", "H[LFL[ LFYF LPTP L[Y[", "HZLFL[ LFYF LPTP",
    "H]ZKYIWGUFQFOGMILKKNKSLVMXOZQ[U[WZYXZVZS USZS", "G]KFK[ YFY[ KPYP", "NVRFR[",
    "JZVFVVUYTZR[P[NZMYLVLT", "G\\KFK[ YFKT POY[", "HYLFL[ L[X[",
    "F^JFJ[ JFR[ ZFR[ ZFZ[", "G]KFK[ KFY[ YFY[", "G]PFNGLIKKJNJSKVLXNZP[T[VZXXYVZSZNYKXIVGTFPF",
    "G\\KFK[ KFTFWGXHYJYMXOWPTQKQ", "G]PFNGLIKKJNJSKVLXNZP[T[VZXXYVZSZNYKXIVGTFPF SWY]", "G\\KFK[ KFTFWGXHYJYLXNWOTPKP RPY[",
    "H\\YIWGTFPFMGKIKKLMMNOOUQWRXSYUYXWZT[P[MZKX", "JZRFR[ KFYF", "G]KFKULXNZQ[S[VZXXYUYF",
    "I[JFR[ ZFR[", "F^HFM[ RFM[ RFW[ \\FW[", "H\\KFY[ YFK[",
    "I[JFRPR[ ZFRP", "H\\YFK[ KFYF K[Y[", "KYOBOb OBVB ObVb",
    "G]IL[b", "KYUBUb NBUB NbUb", "G]JTROZT JTRPZT",
    "I[J[Z[", "LXPFUL PFOGUL", "I\\XMX[ XPVNTMQMONMPLSLUMXOZQ[T[VZXX",
    "H[LFL[ LPNNPMSMUNWPXSXUWXUZS[P[NZLX", "I[XPVNTMQMONMPLSLUMXOZQ[T[VZXX", "I\\XFX[ XPVNTMQMONMPLSLUMXOZQ[T[VZXX",
    "I[LSXSXQWOVNTMQMONMPLSLUMXOZQ[T[VZXX", "MYWFUFSGRJR[ OMVM", "I\\XMX]W`VaTbQbOa XPVNTMQMONMPLSLUMXOZQ[T[VZXX",
    "I\\MFM[ MQPNRMUMWNXQX[", "NVQFRGSFREQF RMR[", "MWRFSGTFSERF SMS^RaPbNb",
    "IZMFM[ WMMW QSX[", "NVRFR[", "CaGMG[ GQJNLMOMQNRQR[ RQUNWMZM\\N]Q][",
    "I\\MMM[ MQPNRMUMWNXQX[", "I\\QMONMPLSLUMXOZQ[T[VZXXYUYSXPVNTMQM", "H[LMLb LPNNPMSMUNWPXSXUWXUZS[P[NZLX",
    "I\\XMXb XPVNTMQMONMPLSLUMXOZQ[T[VZXX", "KXOMO[ OSPPRNTMWM", "J[XPWNTMQMNNMPNRPSUTWUXWXXWZT[Q[NZMX",
    "MYRFRWSZU[W[ OMVM", "I\\MMMWNZP[S[UZXW XMX[", "JZLMR[ XMR[",
    "G]JMN[ RMN[ RMV[ ZMV[", "J[MMX[ XMM[", "JZLMR[ XMR[P_NaLbKb",
    "J[XMM[ MMXM M[X[", "KYTBQEPHPJQMSOSPORSTSUQWPZP\\Q_Tb", "NVRBRb",
    "KYPBSETHTJSMQOQPURQTQUSWTZT\\S_Pb", "F^IUISJPLONOPPTSVTXTZS[Q ISJQLPNPPQTTVUXUZT[Q[O",
)

_PLAIN = (
    "NV", "PURMRR SMSR RURVSVSURU", "NVPMPQ TMTQ",
    "MXQLQY TLTY OQVQ OTVT", "MWRKRX UNSMQMONOPQQTRUSUUSVQVOU", "LYPMQNQOPPOPNONNOMPMSNUNWMNV USTTTUUVVVWUWTVSUS",
    "LXVRURTSSURVOVNUNSORRQSPSNRMPMONOPQSSUUVVV", "PTRMRQ", "OUTKRNQQQSRVTY",
    "OUPKRNSQSSRVPY", "MWRORU OPUT UPOT", "LXRNRV NRVR",
    "PUSVRVRUSUSWRY", "LXNRVR", "PURURVSVSURU",
    "MWVLNX", "MWRMPNOPOSPURVTUUSUPTNRM", "MWPORMRV",
    "MWONQMSMUNUPTROVUV", "MWONQMSMUNUPSQ RQSQURUUSVQVOU", "MWSMSV SMNSVS",
    "MWPMOQQPRPTQUSTURVQVOU PMTM", "MWTMRMPNOPOSPURVTUUSTQRPPQOS", "MWUMQV OMUM",
    "MWQMONOPQQSQUPUNSMQM QQOROUQVSVUUURSQ", "MWUPTRRSPROPPNRMTNUPUSTURVPV", "PURPRQSQSPRP RURVSVSURU",
    "PURPRQSQSPRP SVRVRUSUSWRY", "MWUNORUV", "LXNPVP NTVT",
    "MWONUROV", "NWPNRMSMUNUPRQRRSRSQUP RURVSVSURU", "KYTPTSUTVTWSWQVOUNSMQMONNOMQMSNUOVQWSWUV TQSPQPPQPSQTSTTS",
    "MWRMNV RMVV PSTS", "MWOMOV OMSMUNUPSQ OQSQURUUSVOV", "MXVNTMRMPNOPOSPURVTVVU",
    "MWOMOV OMRMTNUPUSTURVOV", "MWOMOV OMUM OQSQ OVUV", "MVOMOV OMUM OQSQ",
    "MXVNTMRMPNOPOSPURVTVVUVR SRVR", "MWOMOV UMUV OQUQ", "PTRMRV",
    "NUSMSTRVPVOTOS", "MWOMOV UMOS QQUV", "MVOMOV OVUV",
    "LXNMNV NMRV VMRV VMVV", "MWOMOV OMUV UMUV", "MXRMPNOPOSPURVSVUUVSVPUNSMRM",
    "MWOMOV OMSMUNUQSROR", "MXRMPNOPOSPURVSVUUVSVPUNSMRM STVW", "MWOMOV OMSMUNUQSROR RRUV",
    "MWUNSMQMONOOPPTRUSUUSVQVOU", "MWRMRV NMVM", "MXOMOSPURVSVUUVSVM",
    "MWNMRV VMRV", "LXNMPV RMPV RMTV VMTV", "MWOMUV UMOV",
    "MWNMRQRV VMRQ", "MWUMOV OMUM OVUV", "OUTKQKQYTY",
    "MWNLVX", "OUPKSKSYPY", "LXRONU ROVU",
    "MWNVVV", "PVRMUQ", "NWQPTPUQUV URQSPTPUQVSVUU",
    "MWOMOV OSPURVTUUSTQRPPQOS", "MWUQSPRPPQOSPURVSVUU", "MWUMUV USTQRPPQOSPURVTUUS",
    "MWOSUSTQRPPQOSPURVTV", "NVUNTMSMRNRV PPTP", "MWUPUVTXRYPY USTQRPPQOSPURVTUUS",
    "MWOMOV OSPQRPTQUSUV", "PTRLQMRNSMRL RPRV", "PUSLRMSNTMSL SPSXRYQYPX",
    "NWPMPV UPPT RSUV", "PTRMRV", "KYMPMV MSNQOPPPQQRSRV RSSQTPUPVQWSWV",
    "MWOPOV OSPQRPTQUSUV", "MWRPPQOSPURVTUUSTQRP", "MWOPOY OSPURVTUUSTQRPPQOS",
    "MWUPUY USTQRPPQOSPURVTUUS", "NVPPPV PSQQSPTP", "NWUQTPQPPQPRQSTSUTUUTVQVPU",
    "NVRMRUSVTVUU PPTP", "MWUPUV OPOSPURVTUUS", "NVOPRV UPRV",
    "LXNPPV RPPV RPTV VPTV", "MWOPUV UPOV", "MWOPRV UPRVQXPYOY",
    "MWOPUPOVUV", "OUTKSLRNROSQQRSSRURVSXTY", "PTRKRY",
    "OUPKQLRNROQQSRQSRURVQXPY", "MWMMOKQKTMVMWK",
)

_PLAIN_ITALIC = (
    "NV", "PURMRR SMSR RURVSVSURU", "NVPMPQ TMTQ",
    "MXQLQY TLTY OQVQ OTVT", "MWRKRX UNSMQMONOPQQTRUSUUSVQVOU", "LYPMQNQOPPOPNONNOMPMSNUNWMNV USTTTUUVVVWUWTVSUS",
    "LXVRURTSSURVOVNUNSORRQSPSNRMPMONOPQSSUUVVV", "PTRMRQ", "OUTKRNQQQSRVTY",
    "OUPKRNSQSSRVPY", "MWRORU OPUT UPOT", "LXRNRV NRVR",
    "PUSVRVRUSUSWRY", "LXNRVR", "PURURVSVSURU",
    "MWVLNX", "MWRMPNOPOSPURVTUUSUPTNRM", "MWPORMRV",
    "MWONQMSMUNUPTROVUV", "MWONQMSMUNUPSQ RQSQURUUSVQVOU", "MWSMSV SMNSVS",
    "MWPMOQQPRPTQUSTURVQVOU PMTM", "MWTMRMPNOPOSPURVTUUSTQRPPQOS", "MWUMQV OMUM",
    "MWQMONOPQQSQUPUNSMQM QQOROUQVSVUUURSQ", "MWUPTRRSPROPPNRMTNUPUSTURVPV", "PURPRQSQSPRP RURVSVSURU",
    "PURPRQSQSPRP SVRVRUSUSWRY", "MWUNORUV", "LXNPVP NTVT",
    "MWONUROV", "NWPNRMSMUNUPRQRRSRSQUP RURVSVSURU", "KYTPTSUTVTWSWQVOUNSMQMONNOMQMSNUOVQWSWUV TQSPQPPQPSQTSTTS",
    "MWSMMV SMUV OSTS", "MWQMNV QMTMVNVPSQPQ SQURUTTURVNV", "LXVPUNTMRMPNOONQNSOUPVRVTUUT",
    "MXQMNV QMUMVOVQUTTURVNV", "MVQMNV QMVM PQSQ NVSV", "MVQMNV QMVM PQSQ",
    "LXVPUNTMRMPNOONQNSOUPVRVTUUSRS", "MXQMNV WMTV PQUQ", "PUTMQV",
    "OVUMSSRUQVPVOUOT", "MVQMNV VMOS RQTV", "NVRMOV OVTV",
    "LYPMMV PMQV XMQV XMUV", "MXQMNV QMTV WMTV", "LXRMPNOONQNSOUPVRVTUUTVRVPUNTMRM",
    "MWQMNV QMUMVNVPUQSRPR", "LXRMPNOONQNSOUPVRVTUUTVRVPUNTMRM QVPUPTQSRSSTTVUWVW", "MWQMNV QMUMVNVPUQSRPR QRRUSVTVUU",
    "MWVNTMRMPNPPQQTRUSUUSVPVNU", "MVSMPV PMVM", "LXPMNSNUOVRVTUUSWM",
    "MWOMQV WMQV", "KXNMNV SMNV SMSV XMSV", "NWQMTV WMNV",
    "NWQMSQQV WMSQ", "MWQMWMNVTV", "OUTKQKQYTY",
    "MWNLVX", "OUPKSKSYPY", "LXRONU ROVU",
    "MWNVVV", "PVRMUQ", "LWTSSQQPOQNSOUQVSUTS UPTSTUUVVV",
    "MWQMOSPURVTUUSTQRPPQOS", "MWUQSPRPPQOSPURVTV", "LWTSSQQPOQNSOUQVSUTS VMTSTUUVVV",
    "MWOSTSURUQSPRPPQOSPURVTV", "OVVMUMTNSPQVPXOYNY QPUP", "MXUSTQRPPQOSPURVTUUS VPTVSXRYPYOX",
    "MVQMNV OSPQQPSPTQTRSTSUTVUV", "PUSMSNTNTMSM QPRPSQSRRTRUSVTV", "OUSMSNTNTMSM QPRPSQSRRVQXPYOYNX",
    "NVRMOV UPTPRQPS PSQUSVTV", "OTSMQSQURVSV", "JYKPLPMQMSLV MSNQOPQPRQRSQV RSSQTPVPWQWRVTVUWVXV",
    "MWNPOPPQPSOV PSQQRPTPUQURTTTUUVVV", "MWRPPQOSPURVTUUSTQRP", "MXNPOPPQPSNY PSQUSVUUVSUQSPQQPS",
    "MXUSTQRPPQOSPURVTUUS VPSY", "MVOPPPQQQSPV UQTPSPRQQS", "NVTQSPQPPQPRQSRSSTSURVPVOU",
    "NUSMQSQURVSV PPTP", "MWNPOPPQPROTOUPVRVSUTS UPTSTUUVVV", "MWNPOPPQPROTOUPVRVTUURUP",
    "KYLPMPNQNRMTMUNVPVQURSSP RSRUSVUVVUWRWP", "MWOQPPQPRQRUSVTVUU VQUPTPSQQUPVOVNU", "MWNPOPPQPROTOUPVRVSUTS UPSVRXQYOYNX",
    "NVUPOV PQQPSPTQ PUQVSVTU", "OUTKSLRNROSQQRSSRURVSXTY", "PTRKRY",
    "OUPKQLRNROQQSRQSRURVQXPY", "MWMMOKQKTMVMWK",
)

_FONTS = {
    FONT_HERSHEY_SIMPLEX: (9, 12, tuple(_decode_glyphs(_SIMPLEX, 9))),
    FONT_HERSHEY_PLAIN: (5, 4, tuple(_decode_glyphs(_PLAIN, 5))),
    FONT_HERSHEY_PLAIN | 16: (5, 4, tuple(_decode_glyphs(_PLAIN_ITALIC, 5))),
}
