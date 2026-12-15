"""Qt/NumPy implementations of the OpenCV pixel operations used by the GUI.

Arrays use OpenCV's BGR/BGRA channel order. A compatible dst, including
a row-strided ROI, is updated in place and returned.
"""

from functools import lru_cache
from os import fsdecode, path

import numpy as np
from PySide6.QtCore import QBuffer, QIODevice
from PySide6.QtGui import QImage, QImageReader, QImageWriter


INTER_NEAREST = 0
INTER_LINEAR = 1
INTER_AREA = 3

IMREAD_UNCHANGED = -1
IMREAD_GRAYSCALE = 0
IMREAD_COLOR = 1
IMREAD_ANYDEPTH = 2
IMREAD_IGNORE_ORIENTATION = 128
IMWRITE_JPEG_QUALITY = 1
IMWRITE_PNG_COMPRESSION = 16

COLORMAP_VIRIDIS = 16

CV_8U, CV_8S, CV_16U, CV_16S, CV_32S, CV_32F, CV_64F = range(7)
_DEPTHS = tuple(map(np.dtype, (np.uint8, np.int8, np.uint16, np.int16,
                              np.int32, np.float32, np.float64)))

BORDER_CONSTANT, BORDER_REPLICATE, BORDER_REFLECT, BORDER_WRAP, BORDER_REFLECT_101 = range(5)
BORDER_DEFAULT = BORDER_REFLECT_101
BORDER_ISOLATED = 16

RETR_LIST = 1
CHAIN_APPROX_NONE = 1
CHAIN_APPROX_SIMPLE = 2

# The 256 sampled Viridis entries in BGR byte order, as used by OpenCV.
_VIRIDIS = np.frombuffer(bytes.fromhex("""
    540144 560244 570445 590545 5a0746 5c0846 5d0a46 5e0b46 600d47 610e47 631047 641147 651347 671448 681648 691748
    6a1848 6c1a48 6d1b48 6e1c48 6f1d48 701f48 712048 732148 742348 752448 762548 772648 782848 792948 7a2a47 7a2c47
    7b2d47 7c2e47 7d2f47 7e3046 7e3246 7f3346 803446 813545 813745 823845 833944 833a44 843b44 843d43 853e43 853f42
    864042 864142 874241 874441 884540 884640 88473f 89483f 89493e 894a3e 8a4c3e 8a4d3d 8a4e3d 8a4f3c 8b503c 8b513b
    8b523b 8b533a 8c543a 8c5539 8c5639 8c5838 8c5938 8c5a37 8d5b37 8d5c36 8d5d36 8d5e35 8d5f35 8d6034 8d6134 8d6233
    8d6333 8e6432 8e6532 8e6631 8e6731 8e6831 8e6930 8e6a30 8e6b2f 8e6c2f 8e6d2e 8e6e2e 8e6f2e 8e702d 8e712d 8e712c
    8e722c 8e732c 8e742b 8e752b 8e762a 8e772a 8e782a 8e7929 8e7a29 8e7b29 8e7c28 8e7d28 8e7e27 8e7f27 8e8027 8e8126
    8e8226 8e8226 8e8325 8e8425 8e8525 8e8624 8e8724 8e8823 8e8923 8d8a23 8d8b22 8d8c22 8d8d22 8d8e21 8d8f21 8d9021
    8c9121 8c9220 8c9220 8c9320 8c941f 8b951f 8b961f 8b971f 8b981f 8a991f 8a9a1f 8a9b1e 899c1e 899d1e 899e1f 889f1f
    88a01f 88a11f 87a11f 87a21f 86a320 86a420 85a521 85a621 85a722 84a822 83a923 83aa24 82ab25 82ac25 81ad26 81ad27
    80ae28 7faf29 7fb02a 7eb12c 7db22d 7cb32e 7cb42f 7bb531 7ab632 79b634 79b735 78b837 77b938 76ba3a 75bb3b 74bc3d
    73bc3f 72bd40 71be42 70bf44 6fc046 6ec148 6dc14a 6cc24c 6bc34e 6ac450 69c552 68c554 67c656 65c758 64c85a 63c85c
    62c95e 60ca60 5fcb63 5ecb65 5ccc67 5bcd69 5acd6c 58ce6e 57cf70 56d073 54d075 53d177 51d17a 50d27c 4ed37f 4dd381
    4bd484 49d586 48d589 46d68b 45d68e 43d790 41d793 40d895 3ed898 3cd99b 3bd99d 39daa0 37daa2 36dba5 34dba8 32dcaa
    30dcad 2fddb0 2dddb2 2bdeb5 29deb8 28deba 26dfbd 25dfc0 23dfc2 21e0c5 20e0c8 1fe1ca 1de1cd 1ce1d0 1be2d2 1ae2d5
    19e2d8 19e3da 18e3dd 18e3df 18e4e2 19e4e5 19e4e7 1ae5ea 1be5ec 1ce5ef 1de5f1 1ee6f4 20e6f6 21e6f8 23e7fb 25e7fd
"""), dtype=np.uint8).reshape(256, 3)


def _image(src):
    src = np.asarray(src)
    if src.ndim == 1:
        return src[:, None]
    if src.ndim == 3 and src.shape[2] == 1:
        return src[:, :, 0]
    if src.ndim not in (2, 3):
        raise ValueError("expected an image array")
    return src


def _destination(dst, shape, dtype):
    if dst is None:
        return None
    view = _image(dst)
    if view.shape == shape and view.dtype == dtype:
        return view
    return None


def _output(result, dst):
    view = _destination(dst, result.shape, result.dtype)
    if view is None:
        return result
    np.copyto(view, result)
    return dst


def _convert(values, dtype):
    if np.issubdtype(dtype, np.integer):
        np.rint(values, out=values)
        info = np.iinfo(dtype)
        if dtype == np.int32:
            valid = (values >= info.min) & (values <= info.max)
            values[~valid] = info.min
        else:
            np.clip(values, info.min, info.max, out=values)
    return values.astype(dtype, copy=False)


def _resize_axis(src, size, scale, axis, interpolation, full_area, work):
    count = src.shape[axis]
    if size == count and scale == 1:
        return src
    if full_area and count == size * int(scale) and scale == int(scale):
        shape = (*src.shape[:axis], size, int(scale), *src.shape[axis + 1:])
        return src.reshape(shape).mean(axis=axis + 1, dtype=work)

    positions = np.arange(size, dtype=np.float64)
    weight_shape = [1] * src.ndim
    weight_shape[axis] = size
    if full_area:
        start = positions * scale
        end = np.minimum(start + scale, count)
        first = start.astype(np.intp)
        width = end - start
        shape = (*src.shape[:axis], size, *src.shape[axis + 1:])
        result = np.zeros(shape, dtype=work)
        # Each term is the overlap with one source pixel. Normalizing by
        # the available width also handles rounded sizes from fx and fy.
        for tap in range(min(count, int(np.ceil(scale)) + 1)):
            index = first + tap
            overlap = np.maximum(0, np.minimum(end, index + 1) - np.maximum(start, index))
            weight = np.divide(overlap, width, out=np.zeros_like(width), where=width > 0)
            samples = np.take(src, np.minimum(index, count - 1), axis=axis)
            result += samples * weight.astype(work).reshape(weight_shape)
    else:
        if interpolation == INTER_AREA:
            # OpenCV uses two taps when either axis is enlarged.
            start = positions * scale
            first = start.astype(np.intp)
            weight = np.maximum(0, positions + 1 - (first + 1) / scale)
            weight -= np.floor(weight)
        else:
            start = (positions + 0.5) * scale - 0.5
            first = np.floor(start).astype(np.intp)
            weight = start - first
        low = np.clip(first, 0, count - 1)
        high = np.clip(first + 1, 0, count - 1)
        weight = weight.astype(work).reshape(weight_shape)
        result = np.take(src, low, axis=axis) * (1 - weight)
        result += np.take(src, high, axis=axis) * weight
    return result


def resize(src, dsize, dst=None, fx=0, fy=0, interpolation=INTER_LINEAR):
    src = _image(src)
    if src.size == 0:
        raise ValueError("cannot resize an empty image")
    height, width = src.shape[:2]
    out_width, out_height = (0, 0) if dsize is None else dsize
    if out_width > 0 and out_height > 0:
        fx, fy = out_width / width, out_height / height
    else:
        out_width, out_height = round(width * fx), round(height * fy)
    if min(out_width, out_height, fx, fy) <= 0:
        raise ValueError("resize requires a positive size or scale")
    if interpolation not in (INTER_NEAREST, INTER_LINEAR, INTER_AREA):
        raise ValueError("unsupported resize interpolation")
    if (out_width, out_height) == (width, height):
        return _output(src.copy(), dst)
    if interpolation == INTER_NEAREST:
        if fx == int(fx) and fy == int(fy):
            result = src if fx == 1 else src.repeat(int(fx), axis=1)
            if fy != 1:
                result = result.repeat(int(fy), axis=0)
            return _output(result, dst)
        x = np.minimum((np.arange(out_width) * (1 / fx)).astype(np.intp), width - 1)
        y = np.minimum((np.arange(out_height) * (1 / fy)).astype(np.intp), height - 1)
        return _output(src[y[:, None], x], dst)

    # Both OpenCV's linear and area modes use a rounded box average at 2:1.
    if src.dtype == np.uint8 and fx == fy == 0.5 and width == 2 * out_width and height == 2 * out_height:
        total = src[::2, ::2].astype(np.uint16)
        total += src[::2, 1::2]
        total += src[1::2, ::2]
        total += src[1::2, 1::2]
        return _output(((total + 2) >> 2).astype(np.uint8), dst)

    working_dtype = np.float64 if src.dtype in (np.float64, np.int32) else np.float32
    result = src
    full_area = interpolation == INTER_AREA and fx <= 1 and fy <= 1
    # Scale the axis with the smaller relative output first to limit intermediates.
    axes = ((1, out_width, fx), (0, out_height, fy))
    for axis, size, factor in sorted(axes, key=lambda item: item[2]):
        result = _resize_axis(result, size, 1 / factor, axis, interpolation, full_area, working_dtype)
    return _output(np.ascontiguousarray(_convert(result, src.dtype)), dst)


def _read_qimage(image, fmt, dtype, channels=1, order=None):
    image = image.convertToFormat(fmt)
    rows = np.frombuffer(image.constBits(), dtype=dtype).reshape(image.height(), -1)
    pixels = rows[:, :image.width() * channels].reshape(image.height(), image.width(), channels)
    # Own the returned storage because QImage may free the padded rows on return.
    if order is None:
        return pixels[:, :, 0].copy() if channels == 1 else pixels.copy()
    result = np.empty((*pixels.shape[:2], len(order)), dtype=dtype)
    for target, source in enumerate(order):
        result[:, :, target] = pixels[:, :, source]
    return result


def _gray8(bgr):
    # Coefficients match the fixed-point BT.601 BGR conversion.
    blue, green, red = (bgr[..., c].astype(np.uint32) for c in range(3))
    return ((3735 * blue + 19235 * green + 9798 * red + 16384) >> 15).astype(np.uint8)


def imdecode(buf, flags):
    data = bytes(buf) if isinstance(buf, (bytes, bytearray, memoryview)) else np.asarray(buf).tobytes()
    if not data:
        return None
    buffer = QBuffer()
    buffer.setData(data)
    buffer.open(QIODevice.OpenModeFlag.ReadOnly)
    reader = QImageReader(buffer)
    unchanged = flags == IMREAD_UNCHANGED
    reader.setAutoTransform(not unchanged and not (flags & IMREAD_IGNORE_ORIENTATION))
    image = reader.read()
    if image.isNull():
        return None

    fmt = QImage.Format
    keep_depth = unchanged or bool(flags & IMREAD_ANYDEPTH)
    grayscale = image.format() in (fmt.Format_Grayscale8, fmt.Format_Grayscale16)
    want_color = bool(flags & IMREAD_COLOR) if not unchanged else not grayscale
    keep_alpha = unchanged and image.hasAlphaChannel()
    if keep_depth and (image.format() == fmt.Format_Grayscale16 or image.depth() == 64):
        if not want_color:
            return _read_qimage(image, fmt.Format_Grayscale16, np.uint16)
        order = (2, 1, 0, 3) if keep_alpha else (2, 1, 0)
        return _read_qimage(image, fmt.Format_RGBA64, np.uint16, 4, order)

    if keep_alpha:
        return _read_qimage(image, fmt.Format_RGBA8888, np.uint8, 4, (2, 1, 0, 3))
    if want_color:
        return _read_qimage(image, fmt.Format_BGR888, np.uint8, 3)
    if grayscale:
        return _read_qimage(image, fmt.Format_Grayscale8, np.uint8)
    return _gray8(_read_qimage(image, fmt.Format_BGR888, np.uint8, 3))


def imwrite(filename, img, params=None):
    img = _image(img)
    if img.size == 0:
        return False
    filename = fsdecode(filename)
    suffix = path.splitext(filename)[1].lower()
    if img.dtype != np.uint8 and not (img.dtype == np.uint16 and suffix == ".png"):
        img = _convert(img.astype(np.float64), np.dtype(np.uint8))

    fmt = QImage.Format
    if img.ndim == 2:
        pixel_format = fmt.Format_Grayscale16 if img.dtype == np.uint16 else fmt.Format_Grayscale8
    elif img.shape[2] == 3 and img.dtype == np.uint8:
        pixel_format = fmt.Format_BGR888
    elif img.shape[2] in (3, 4):
        if img.shape[2] == 3:
            rgba = np.full((*img.shape[:2], 4), 65535, dtype=np.uint16)
            rgba[:, :, :3] = img[:, :, ::-1]
            img = rgba
            pixel_format = fmt.Format_RGBX64
        else:
            img = img[:, :, [2, 1, 0, 3]]
            pixel_format = fmt.Format_RGBA64 if img.dtype == np.uint16 else fmt.Format_RGBA8888
    else:
        raise ValueError("imwrite expects a grayscale, BGR or BGRA image")

    pixels = np.ascontiguousarray(img)
    height, width = pixels.shape[:2]
    image = QImage(pixels.data, width, height, pixels.strides[0], pixel_format)
    writer = QImageWriter(filename)
    if params is not None:
        if len(params) % 2:
            raise ValueError("imwrite parameters must be key/value pairs")
        for key, value in zip(params[::2], params[1::2]):
            if key == IMWRITE_JPEG_QUALITY and suffix in (".jpg", ".jpeg", ".jpe"):
                writer.setQuality(max(0, min(100, int(value))))
            elif key == IMWRITE_PNG_COMPRESSION and suffix == ".png":
                # Qt expresses PNG compression via inverse quality, from 0 to 100.
                writer.setQuality(100 - round(max(0, min(9, int(value))) * 100 / 9))
    return writer.write(image)


def applyColorMap(src, colormap, dst=None):
    src = _image(src)
    if src.dtype != np.uint8 or (src.ndim == 3 and src.shape[2] != 3):
        raise ValueError("applyColorMap expects an 8-bit grayscale or BGR image")
    if np.isscalar(colormap):
        if colormap != COLORMAP_VIRIDIS:
            raise ValueError("unsupported colormap")
        lut = _VIRIDIS
    else:
        lut = _image(colormap)
        if lut.dtype != np.uint8 or lut.shape not in ((256, 1), (256, 1, 3)):
            raise ValueError("a colormap must be a 256-by-1 grayscale or BGR array")
        lut = lut[:, 0]
    return _output(lut[_gray8(src) if src.ndim == 3 else src], dst)


@lru_cache(maxsize=8)
def _weighted_lut(alpha, beta, gamma):
    # Cache the recurring 8-bit panel blends. Emulate the two float32
    # multiply-adds with one rounding at each stage.
    values = np.arange(256, dtype=np.float64)
    tail = (values * float(np.float32(beta)) + float(np.float32(gamma))).astype(np.float32)
    table = (values[:, None] * float(np.float32(alpha)) + tail).astype(np.float32)
    return _convert(table, np.dtype(np.uint8))


def addWeighted(src1, alpha, src2, beta, gamma, dst=None, dtype=-1):
    src1, src2 = _image(src1), _image(src2)
    if src1.shape != src2.shape or (dtype < 0 and src1.dtype != src2.dtype):
        raise ValueError("addWeighted expects matching images or an explicit output depth")
    depth = src1.dtype if dtype < 0 else _DEPTHS[dtype & 7]
    if src1.dtype == src2.dtype == np.uint8 and depth == np.uint8:
        return _output(_weighted_lut(alpha, beta, gamma)[src1, src2], dst)
    result = np.multiply(src1, alpha, dtype=np.float64)
    result += np.multiply(src2, beta, dtype=np.float64)
    result += gamma
    return _output(_convert(result, depth), dst)


def boundingRect(array):
    array = _image(array)
    if array.dtype in (np.uint8, np.int8):
        if array.ndim != 2:
            raise ValueError("boundingRect expects a single-channel mask")
        rows = np.flatnonzero(array.any(axis=1))
        if not len(rows):
            return (0, 0, 0, 0)
        cols = np.flatnonzero(array.any(axis=0))
        x0, x1, y0, y1 = int(cols[0]), int(cols[-1]), int(rows[0]), int(rows[-1])
    else:
        if array.dtype not in (np.int32, np.float32) or array.shape[-1] != 2:
            raise ValueError("boundingRect expects int32 or float32 (x, y) points")
        points = array.reshape(-1, 2)
        if not len(points):
            return (0, 0, 0, 0)
        x0, y0 = map(int, np.floor(points.min(axis=0)))
        x1, y1 = map(int, np.floor(points.max(axis=0)))
    return (x0, y0, x1 - x0 + 1, y1 - y0 + 1)


def _mask_where(mask, shape, per_channel=False):
    if mask is None or np.size(mask) == 0:
        return True
    mask = _image(mask)
    if mask.shape == shape[:2]:
        return mask[..., None] != 0 if len(shape) == 3 else mask != 0
    if per_channel and mask.shape == shape:
        return mask != 0
    raise ValueError("mask dimensions must match the image")


def bitwise_or(src1, src2, dst=None, mask=None):
    src1 = _image(src1)
    if np.isscalar(src2) or isinstance(src2, tuple):
        channels = src1.shape[2] if src1.ndim == 3 else 1
        values = np.atleast_1d(src2).astype(np.float64)
        if channels > 1 and values.size < channels:
            values = np.pad(values, (0, channels - values.size))
        src2 = _convert(values[:channels], src1.dtype)
    else:
        src2 = _image(src2)
        if src2.shape != src1.shape or src2.dtype != src1.dtype:
            raise ValueError("bitwise_or expects matching images or a scalar")

    where = _mask_where(mask, src1.shape)
    view = _destination(dst, src1.shape, src1.dtype)
    result = (np.empty_like(src1) if where is True else np.zeros_like(src1)) if view is None else view
    bits = np.dtype(f"u{src1.itemsize}")
    np.bitwise_or(src1.view(bits), src2.view(bits), out=result.view(bits), where=where)
    return result if view is None else dst


def copyTo(src, mask, dst=None):
    src = _image(src)
    where = _mask_where(mask, src.shape, per_channel=True)
    view = _destination(dst, src.shape, src.dtype)
    if view is None:
        if where is True:
            return src.copy()
        result = np.zeros_like(src)
    else:
        result = view
    np.copyto(result, src, where=where)
    return result if view is None else dst


def _morph(src, kernel, dst, anchor, iterations, border_type, border_value, eroding):
    src = _image(src)
    if iterations < 0:
        raise ValueError("iterations must be nonnegative")
    if kernel is None or np.size(kernel) == 0:
        kernel = np.ones((3, 3), dtype=bool)
    else:
        kernel = np.asarray(kernel) != 0
    kh, kw = kernel.shape
    ax, ay = (-1, -1) if anchor is None else anchor
    ax, ay = kw // 2 if ax == -1 else ax, kh // 2 if ay == -1 else ay
    if not (0 <= ax < kw and 0 <= ay < kh):
        raise ValueError("anchor must be within the kernel")
    border_type &= ~BORDER_ISOLATED
    modes = {BORDER_CONSTANT: "constant", BORDER_REPLICATE: "edge",
             BORDER_REFLECT: "symmetric", BORDER_REFLECT_101: "reflect"}
    if border_type not in modes:
        raise ValueError("unsupported morphology border type")
    reduce = np.minimum if eroding else np.maximum
    height, width = src.shape[:2]
    rectangular = kernel.all()
    if rectangular and iterations > 1:
        kh, kw = 1 + iterations * (kh - 1), 1 + iterations * (kw - 1)
        ax, ay = iterations * ax, iterations * ay
        iterations = 1

    neutral = False
    if border_type == BORDER_CONSTANT:
        if border_value is None:
            bound = np.iinfo(src.dtype) if src.dtype.kind in "iu" else np.finfo(src.dtype)
            border_value = bound.max if eroding else bound.min
            neutral = True
        else:
            channels = src.shape[2] if src.ndim == 3 else 1
            values = np.atleast_1d(border_value).astype(np.float64)
            values = np.pad(values, (0, max(0, channels - len(values))))
            border_value = _convert(values[:channels], src.dtype)

    def pad(image, y, x):
        padding = (y, x) + (((0, 0),) if image.ndim == 3 else ())
        if border_type != BORDER_CONSTANT or neutral:
            kwargs = {"constant_values": border_value} if neutral else {}
            return np.pad(image, padding, mode=modes[border_type], **kwargs)
        expanded = np.empty((height + sum(y), width + sum(x)) + image.shape[2:], dtype=image.dtype)
        expanded[...] = border_value
        expanded[y[0]:y[0] + height, x[0]:x[0] + width] = image
        return expanded

    result = src
    for _ in range(iterations):
        if rectangular:
            # Separate the two axes and reduce shifted views without stacking them.
            padded = pad(result, (0, 0), (ax, kw - 1 - ax)) if kw > 1 else result
            result = padded[:, :width].copy()
            for x in range(1, kw):
                reduce(result, padded[:, x:x + width], out=result)
            if kh > 1:
                padded = pad(result, (ay, kh - 1 - ay), (0, 0))
                result = padded[:height].copy()
                for y in range(1, kh):
                    reduce(result, padded[y:y + height], out=result)
        else:
            active_y, active_x = np.nonzero(kernel)
            if not active_y.size:
                # OpenCV uses the top-left sample for a kernel with no active taps.
                active_y, active_x = (0,), (0,)
            padded = pad(result, (ay, kh - 1 - ay), (ax, kw - 1 - ax))
            taps = iter(zip(active_y, active_x))
            y, x = next(taps)
            result = padded[y:y + height, x:x + width].copy()
            for y, x in taps:
                reduce(result, padded[y:y + height, x:x + width], out=result)
    return _output(result if result is not src else src.copy(), dst)


def erode(src, kernel, dst=None, anchor=(-1, -1), iterations=1,
          borderType=BORDER_CONSTANT, borderValue=None):
    return _morph(src, kernel, dst, anchor, iterations, borderType, borderValue, True)


def dilate(src, kernel, dst=None, anchor=(-1, -1), iterations=1,
           borderType=BORDER_CONSTANT, borderValue=None):
    return _morph(src, kernel, dst, anchor, iterations, borderType, borderValue, False)


# Clockwise neighbors in screen coordinates. Border following visits them
# counterclockwise starting from the background beside the current pixel.
_NEIGHBORS = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))
_NEXT_BACKTRACK = tuple(
    _NEIGHBORS.index((next_x - dx, next_y - dy))
    for (dx, dy), (next_x, next_y) in zip(_NEIGHBORS, _NEIGHBORS[1:] + _NEIGHBORS[:1])
)
_SCAN_DIRECTIONS = tuple(tuple((start - i) % 8 for i in range(8)) for start in range(8))
_SIDE_BIT = (1, 0, 0, 0, 2, 0, 0, 0)


def _trace_border(pixels, seen, offsets, start, backtrack):
    points = []
    current = start
    first_step = None
    while True:
        visited = 0
        for direction in _SCAN_DIRECTIONS[backtrack]:
            neighbor = current + offsets[direction]
            if pixels[neighbor]:
                break
            visited |= _SIDE_BIT[direction]
        else:
            seen[current] |= visited
            return [current]
        seen[current] |= visited
        if first_step is None:
            first_step = neighbor
        elif current == start and neighbor == first_step:
            return points
        points.append(current)
        current = neighbor
        backtrack = _NEXT_BACKTRACK[direction]


def findContours(image, mode, method, contours=None, hierarchy=None, offset=None):
    """Return OpenCV-style contours and hierarchy for a uint8 mask in RETR_LIST mode."""
    image = _image(image)
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("findContours expects a single-channel uint8 mask")
    if mode != RETR_LIST or method not in (CHAIN_APPROX_NONE, CHAIN_APPROX_SIMPLE):
        raise ValueError("unsupported contour mode or approximation method")
    padded = np.pad(image != 0, 1)
    stride = padded.shape[1]
    pixels = padded.tobytes()
    seen = bytearray(len(pixels))
    offsets = tuple(dx + stride * dy for dx, dy in _NEIGHBORS)
    # An exterior or hole border can only start at a horizontal transition.
    rows, cols = np.nonzero(padded[:, :-1] != padded[:, 1:])
    shift_x, shift_y = (0, 0) if offset is None else offset
    found = []
    for left in (rows * stride + cols).tolist():
        if pixels[left]:
            start, backtrack = left, 0
        else:
            start, backtrack = left + 1, 4
        if seen[start] & _SIDE_BIT[backtrack]:
            continue
        points = np.asarray(_trace_border(pixels, seen, offsets, start, backtrack), dtype=np.intp)
        if method == CHAIN_APPROX_SIMPLE and len(points) > 2:
            steps = np.roll(points, -1) - points
            points = points[steps != np.roll(steps, 1)]
        xy = np.empty((len(points), 1, 2), dtype=np.int32)
        xy[:, 0, 0] = points % stride + shift_x - 1
        xy[:, 0, 1] = points // stride + shift_y - 1
        found.append(xy)
    if not found:
        return (), None

    found.reverse()
    count = len(found)
    links = np.full((1, count, 4), -1, dtype=np.int32)
    links[0, :-1, 0] = np.arange(1, count)
    links[0, 1:, 1] = np.arange(count - 1)
    return tuple(found), _output(links, hierarchy)
