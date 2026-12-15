"""Streaming MP4 export for uint8 BGR replay frames."""

from contextlib import ExitStack, contextmanager
import ctypes
from fractions import Fraction
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import uuid

import numpy as np


class VideoWriterError(RuntimeError):
    """The MP4 could not be encoded or saved."""


@contextmanager
def open_mp4_writer(path, fps, size):
    """Yield a frame writer and replace path only after successful finalization."""
    width, height = size
    if width <= 0 or height <= 0 or width % 2 or height % 2:
        raise VideoWriterError("MP4 requires positive, even frame dimensions")
    if not math.isfinite(fps) or fps <= 0:
        raise VideoWriterError("MP4 frame rate must be finite and positive")
    rate = Fraction(str(fps)).limit_denominator(1_000_000)
    if not rate or rate.numerator > 0xFFFFFFFF or rate > 10_000_000:
        raise VideoWriterError(f"MP4 frame rate is out of range: {fps}")

    if sys.platform == "win32":
        backend = _MediaFoundationWriter
    elif sys.platform.startswith("linux"):
        backend = _FFmpegWriter
    else:
        raise VideoWriterError(f"MP4 export is unavailable on {sys.platform}")

    destination = Path(path).absolute()
    try:
        fd, filename = tempfile.mkstemp(
            suffix=".mp4", prefix=".replay-", dir=destination.parent)
        staging = Path(filename)
        try:
            os.close(fd)
            with ExitStack() as resources:
                writer = backend(staging, size, rate, resources)
                frame_count = 0
                accepting_frames = True

                def write_frame(frame):
                    nonlocal frame_count
                    if not accepting_frames:
                        raise VideoWriterError("MP4 writer is closed")
                    if frame.dtype != np.uint8 or frame.shape != (height, width, 3):
                        raise VideoWriterError(
                            f"expected a {width}x{height} uint8 BGR frame")
                    writer.write(frame, frame_count)
                    frame_count += 1

                try:
                    yield write_frame
                finally:
                    accepting_frames = False
                if not frame_count:
                    raise VideoWriterError("MP4 contains no frames")
                writer.finish()
            if not staging.stat().st_size:
                raise VideoWriterError("encoder produced an empty MP4")
            staging.replace(destination)
        finally:
            staging.unlink(missing_ok=True)
    except OSError as exc:
        raise VideoWriterError(str(exc)) from exc


class _FFmpegWriter:
    def __init__(self, path, size, rate, resources):
        width, height = size
        # A file can collect diagnostics while the caller is feeding the pipe.
        self._stderr = resources.enter_context(tempfile.TemporaryFile())
        try:
            self._process = subprocess.Popen(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
                 "-f", "rawvideo", "-pixel_format", "bgr24",
                 "-video_size", f"{width}x{height}",
                 "-framerate", f"{rate.numerator}/{rate.denominator}",
                 "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "veryfast",
                 "-pix_fmt", "yuv420p", "-f", "mp4", "-y", os.fspath(path)],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._stderr,
            )
        except FileNotFoundError as exc:
            raise VideoWriterError("system ffmpeg was not found on PATH") from exc
        resources.callback(self._close)

    def write(self, frame, _index):
        try:
            self._process.stdin.write(memoryview(np.ascontiguousarray(frame)).cast("B"))
        except BrokenPipeError as exc:
            raise self._failure(self._process.wait()) from exc

    def finish(self):
        try:
            self._process.stdin.close()
        except BrokenPipeError as exc:
            raise self._failure(self._process.wait()) from exc
        status = self._process.wait()
        if status:
            raise self._failure(status)

    def _failure(self, status):
        size = self._stderr.seek(0, os.SEEK_END)
        self._stderr.seek(max(0, size - 4096))
        detail = self._stderr.read().decode("utf-8", errors="replace").strip()
        return VideoWriterError(f"ffmpeg exited with code {status}" +
                                (f": {detail}" if detail else ""))

    def _close(self):
        if self._process.poll() is None:
            self._process.kill()
        try:
            self._process.stdin.close()
        except BrokenPipeError:
            pass
        finally:
            self._process.wait()


_HRESULT = ctypes.c_long
_UINT32 = ctypes.c_uint32
_UINT64 = ctypes.c_uint64
_INT64 = ctypes.c_int64
_PTR = ctypes.c_void_p


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", _UINT32), ("Data2", ctypes.c_uint16), ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_uint8 * 8),
    ]


def _guid(value):
    return _GUID.from_buffer_copy(uuid.UUID(value).bytes_le)


def _video_subtype(fourcc):
    code = int.from_bytes(fourcc, "little")
    return _guid(f"{code:08x}-0000-0010-8000-00aa00389b71")


# GUIDs and COM method slots below are defined by mfapi.h, mfobjects.h,
# and mfreadwrite.h in the Windows SDK. Slots include the inherited methods.
_MF_MT_MAJOR_TYPE = _guid("48eba18e-f8c9-4687-bf11-0a74c9f96a8f")
_MF_MT_SUBTYPE = _guid("f7e34c9a-42e8-4714-b74b-cb29d72c35e5")
_MF_MT_AVG_BITRATE = _guid("20332624-fb0d-4d9e-bd0d-cbf6786c102e")
_MF_MT_INTERLACE_MODE = _guid("e2724bb8-e676-4806-b4b2-a8d6efb44ccd")
_MF_MT_FRAME_SIZE = _guid("1652c33d-d6b2-4012-b834-72030849a37d")
_MF_MT_FRAME_RATE = _guid("c459a2e8-3d2c-4e44-b132-fee5156c7bb0")
_MF_MT_PIXEL_ASPECT_RATIO = _guid("c6376a1e-8d0a-4027-be45-6d9a0ad39bb6")
_MF_MEDIA_TYPE_VIDEO = _video_subtype(b"vids")
_MF_VIDEO_FORMAT_H264 = _video_subtype(b"H264")
_MF_VIDEO_FORMAT_NV12 = _video_subtype(b"NV12")


def _check(status, operation):
    if status < 0:
        code = status & 0xFFFFFFFF
        raise VideoWriterError(f"Windows Media Foundation {operation} failed (0x{code:08X})")


def _mf_function(dll, name, *argtypes, result=_HRESULT):
    function = getattr(dll, name)
    function.argtypes = argtypes
    function.restype = result
    return function


def _com_method(pointer, slot, argtypes, result=_HRESULT):
    vtable = ctypes.cast(pointer, ctypes.POINTER(ctypes.POINTER(_PTR))).contents
    return ctypes.WINFUNCTYPE(result, _PTR, *argtypes)(vtable[slot])


def _call(pointer, slot, name, argtypes=(), *args):
    _check(_com_method(pointer, slot, argtypes)(pointer, *args), name)


def _release(pointer):
    _com_method(pointer, 2, (), _UINT32)(pointer)


def _create(resources, function, *args):
    pointer = _PTR()
    _check(function(*args, ctypes.byref(pointer)), function.__name__)
    resources.callback(_release, pointer)
    return pointer


def _set_guid(media_type, key, value):
    guid_pointer = ctypes.POINTER(_GUID)
    _call(media_type, 24, "SetGUID", (guid_pointer, guid_pointer),
          ctypes.byref(key), ctypes.byref(value))


def _set_uint32(media_type, key, value):
    _call(media_type, 21, "SetUINT32", (ctypes.POINTER(_GUID), _UINT32),
          ctypes.byref(key), value)


def _set_pair(media_type, key, high, low):
    _call(media_type, 22, "SetUINT64", (ctypes.POINTER(_GUID), _UINT64),
          ctypes.byref(key), (high << 32) | low)


def _to_nv12(frame):
    # BT.601 limited-range YUV with one interleaved UV pair per 2x2 block.
    blue, green, red = frame.astype(np.int32).transpose(2, 0, 1)
    height, width = blue.shape
    nv12 = np.empty((height + height // 2, width), dtype=np.uint8)
    nv12[:height] = ((66 * red + 129 * green + 25 * blue + 128) >> 8) + 16

    def average_blocks(channel):
        return ((channel[::2, ::2] + channel[1::2, ::2] +
                 channel[::2, 1::2] + channel[1::2, 1::2] + 2) >> 2)

    red, green, blue = map(average_blocks, (red, green, blue))
    nv12[height:, ::2] = ((-38 * red - 74 * green + 112 * blue + 128) >> 8) + 128
    nv12[height:, 1::2] = ((112 * red - 94 * green - 18 * blue + 128) >> 8) + 128
    return nv12


class _MediaFoundationWriter:
    def __init__(self, path, size, rate, resources):
        try:
            ole32 = ctypes.WinDLL("ole32.dll", winmode=0x800)
            mfplat = ctypes.WinDLL("mfplat.dll", winmode=0x800)
            mfreadwrite = ctypes.WinDLL("mfreadwrite.dll", winmode=0x800)
        except OSError as exc:
            raise VideoWriterError("Windows Media Foundation is unavailable") from exc

        initialize_com = _mf_function(ole32, "CoInitializeEx", _PTR, _UINT32)
        status = initialize_com(None, 0)  # COINIT_MULTITHREADED
        if (status & 0xFFFFFFFF) != 0x80010106:  # RPC_E_CHANGED_MODE, already in an STA
            _check(status, "CoInitializeEx")
            resources.callback(_mf_function(ole32, "CoUninitialize", result=None))
        startup = _mf_function(mfplat, "MFStartup", _UINT32, _UINT32)
        _check(startup(0x00020070, 0), "MFStartup")
        resources.callback(_mf_function(mfplat, "MFShutdown"))

        out_ptr = ctypes.POINTER(_PTR)
        create_sink = _mf_function(mfreadwrite, "MFCreateSinkWriterFromURL",
                                   ctypes.c_wchar_p, _PTR, _PTR, out_ptr)
        create_type = _mf_function(mfplat, "MFCreateMediaType", out_ptr)
        self._create_buffer = _mf_function(mfplat, "MFCreateMemoryBuffer", _UINT32, out_ptr)
        self._create_sample = _mf_function(mfplat, "MFCreateSample", out_ptr)

        self._sink = _create(resources, create_sink, os.fspath(path), None, None)
        self._stream = _UINT32()
        self._rate = rate
        width, height = size
        bitrate = max(500_000, min(50_000_000, int(width * height * float(rate) * 0.23)))
        # High capture rates can exceed the software encoder's media-type limit.
        # Keep the input and output types in agreement and let the timestamps
        # carry the requested playback rate, with one sample for every frame.
        nominal_rate = rate
        while nominal_rate > 120:
            nominal_rate /= 2
        with ExitStack() as media_types:
            output = _create(media_types, create_type)
            self._configure_type(output, _MF_VIDEO_FORMAT_H264, size, nominal_rate)
            _set_uint32(output, _MF_MT_AVG_BITRATE, bitrate)
            _call(self._sink, 3, "AddStream", (_PTR, ctypes.POINTER(_UINT32)),
                  output, ctypes.byref(self._stream))

            input_type = _create(media_types, create_type)
            self._configure_type(input_type, _MF_VIDEO_FORMAT_NV12, size, nominal_rate)
            _call(self._sink, 4, "SetInputMediaType", (_UINT32, _PTR, _PTR),
                  self._stream, input_type, None)

        _call(self._sink, 5, "BeginWriting")

    @staticmethod
    def _configure_type(media_type, subtype, size, rate):
        _set_guid(media_type, _MF_MT_MAJOR_TYPE, _MF_MEDIA_TYPE_VIDEO)
        _set_guid(media_type, _MF_MT_SUBTYPE, subtype)
        _set_uint32(media_type, _MF_MT_INTERLACE_MODE, 2)  # Progressive
        _set_pair(media_type, _MF_MT_FRAME_SIZE, *size)
        _set_pair(media_type, _MF_MT_FRAME_RATE, rate.numerator, rate.denominator)
        _set_pair(media_type, _MF_MT_PIXEL_ASPECT_RATIO, 1, 1)

    def write(self, frame, index):
        pixels = _to_nv12(frame)
        byte_count = pixels.nbytes
        with ExitStack() as resources:
            buffer = _create(resources, self._create_buffer, byte_count)
            data = _PTR()
            uint32_pointer = ctypes.POINTER(_UINT32)
            _call(buffer, 3, "Lock", (ctypes.POINTER(_PTR), uint32_pointer, uint32_pointer),
                  ctypes.byref(data), None, None)
            try:
                ctypes.memmove(data, pixels.ctypes.data, byte_count)
            finally:
                _call(buffer, 4, "Unlock")
            _call(buffer, 6, "SetCurrentLength", (_UINT32,), byte_count)
            sample = _create(resources, self._create_sample)
            _call(sample, 42, "AddBuffer", (_PTR,), buffer)

            # Derive each timestamp from the frame index to avoid rounding drift.
            ticks = 10_000_000 * self._rate.denominator
            start = index * ticks // self._rate.numerator
            end = (index + 1) * ticks // self._rate.numerator
            _call(sample, 36, "SetSampleTime", (_INT64,), start)
            _call(sample, 38, "SetSampleDuration", (_INT64,), end - start)
            _call(self._sink, 6, "WriteSample", (_UINT32, _PTR), self._stream, sample)

    def finish(self):
        _call(self._sink, 11, "Finalize")
