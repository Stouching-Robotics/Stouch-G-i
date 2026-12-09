"""STM32 USB CDC receiver, copied from ``modules/hand/hand.py``.

The original lives in ``modules.hand.hand`` which pulls in torch / protobuf /
polyscope at import time.  This copy is functionally identical but only
imports the pure-numpy modules, so the lightweight runtime stays dependency-
free.
"""

from __future__ import annotations

import threading
import time
from typing import Callable

import numpy as np
from loguru import logger
from scipy.spatial.transform import Rotation as R

from common.datamodels import ImuMsg
from algorithm.hand.safety import DeviceTimestampClock, QuaternionStreamFilter
from common.usb_cdc import (
    BLUETOOTH_DONGLE_PID,
    LINK_KIND_BLUETOOTH,
    LINK_KIND_USB,
    is_supported_version,
    USB_TYPE_ADC_MATRIX,
    USB_TYPE_IMU_Q14,
    USB_TYPE_STATUS,
    AdcMatrixAssembler,
    UsbCdcFrameParser,
    decode_imu_q14_payload,
    find_stm32_cdc_port,
    remap_physical_to_hand,
    readable_imu_mask,
)
from common.ring_buffer import RingBuffer
from algorithm.utils import correct_imu_quaternion_axes

EXPECTED_IMU_IDS = [f"imu_{i}" for i in range(16)]


_SERIAL_READ_LIMIT = 4096


def _read_serial_available(serial_handle) -> bytes:
    """Read whatever bytes the CDC driver already has buffered.

    ``serial_handle.read(4096)`` waits for a nearly full 4 KiB block (or the
    200 ms timeout) on Windows, batching ~6-8 IMU samples per host read and
    collapsing the 80 Hz device stream to ~10-16 Hz.  Block for one byte when
    idle, then immediately drain the driver's current buffer.
    """
    available = int(serial_handle.in_waiting)
    read_size = min(max(available, 1), _SERIAL_READ_LIMIT)
    return serial_handle.read(read_size)


def hand_usb_receiver(
        kill_switch: threading.Event,
        serial_port: str | None,
        usb_vid: int,
        usb_pid: int,
        channel_to_hand: list[int],
        buffer: RingBuffer,
        status_callback: Callable[[list[str]], None] | None = None,
        pressure_buffer: RingBuffer | None = None,
        physical_buffer: RingBuffer | None = None,
        pressure_frame_buffer: RingBuffer | None = None,
):
    """Receive STM32 Q14 IMU frames and publish normalized ``ImuMsg`` data.

    ``physical_buffer``: when given, receives one tuple per Q14 frame
    ``(quaternions_xyzw, present_mask, sequence, sys_ticks)`` holding the raw
    pre-remap / pre-filter physical-channel quaternions (SDK "raw IMU" view).

    ``pressure_frame_buffer``: when given, receives the full
    ``UsbAdcMatrixFrame`` (sequence + scan_time_us + samples) instead of only
    the 16x16 sample array.  ``pressure_buffer`` keeps its legacy behavior.
    """

    try:
        import serial
    except ImportError:
        logger.error("STM32 USB CDC 需要 pyserial，请执行: pip install pyserial")
        if status_callback:
            status_callback(EXPECTED_IMU_IDS)
        return

    n_frame = 0
    diag_t = time.time()
    diag_n_frame = 0
    stream_filter = QuaternionStreamFilter()
    device_clock = DeviceTimestampClock()
    # The pressure dialect follows the link, exactly as ``glove_io.streams``
    # decides it: a Bluetooth dongle's pid means the compressing firmware with
    # its sparse/bitmap patches, anything else the fixed 384-byte picture.  The
    # caller passes the ids of the link it means to open (``apply_live_link_ids``
    # rebinds them to the one the port is on now), so this is the same answer the
    # viewer would give for the same hand.
    link_kind = (LINK_KIND_BLUETOOTH if usb_pid == BLUETOOTH_DONGLE_PID
                 else LINK_KIND_USB)
    parser = UsbCdcFrameParser(link_kind=link_kind)
    matrix_assembler = AdcMatrixAssembler(link_kind=link_kind)
    absent_streak = np.zeros(16, dtype=np.int32)
    rejected_streak = np.zeros(16, dtype=np.int32)
    calibration_status = np.full(16, 0xFF, dtype=np.uint8)
    last_missing_ids: list[str] | None = None
    last_payload_error: str | None = None
    reported_status: str | None = None
    pressure_frame_count = 0
    diag_pressure_count = 0
    serial_handle = None
    active_port: str | None = None

    while not kill_switch.is_set():
        if serial_handle is None:
            try:
                active_port = serial_port or find_stm32_cdc_port(usb_vid, usb_pid)
            except Exception as exc:
                logger.warning(f"[IMU] 枚举串口失败: {exc}")
                active_port = None

            if not active_port:
                if status_callback and last_missing_ids != EXPECTED_IMU_IDS:
                    status_callback(EXPECTED_IMU_IDS)
                    last_missing_ids = EXPECTED_IMU_IDS.copy()
                logger.warning(
                    f"[IMU] 未找到 STM32 CDC (VID={usb_vid:04X}, PID={usb_pid:04X})")
                kill_switch.wait(1.0)
                continue

            try:
                serial_handle = serial.Serial(
                    active_port, baudrate=115200, timeout=0.2)
                parser.reset()
                logger.info(f"[IMU] STM32 USB CDC 已连接: {active_port}")
            except (serial.SerialException, OSError) as exc:
                logger.warning(f"[IMU] 打开串口失败 ({active_port}): {exc}")
                serial_handle = None
                kill_switch.wait(1.0)
                continue

        try:
            raw = _read_serial_available(serial_handle)
        except (serial.SerialException, OSError) as exc:
            logger.warning(f"[IMU] STM32 USB CDC 断开 ({active_port}): {exc}")
            try:
                serial_handle.close()
            except Exception:
                pass
            serial_handle = None
            if status_callback:
                status_callback(EXPECTED_IMU_IDS)
            last_missing_ids = EXPECTED_IMU_IDS.copy()
            kill_switch.wait(0.5)
            continue

        if not raw:
            continue

        for usb_frame in parser.feed(raw):
            if not is_supported_version(usb_frame.version):
                logger.error(
                    f"[IMU] 不支持的 STM32 USB 协议版本: {usb_frame.version}")
                continue

            if usb_frame.message_type == USB_TYPE_STATUS:
                status_text = usb_frame.payload.decode("utf-8", errors="replace").strip()
                if status_text and status_text != reported_status:
                    logger.info(f"[STM32] 上电状态报告:\n{status_text}")
                    reported_status = status_text
                continue
            if usb_frame.message_type == USB_TYPE_ADC_MATRIX:
                # 0x03 是三层同型：整图与只带变化点的稀疏/位图补丁。组装器把
                # 补丁合并到上一张整图上，这里拿到的永远是整图；补丁先于首帧
                # 到达时返回 None（中途接上链路时的正常现象），不推缓冲。
                # 三段式只属于蓝牙链路；有线链路按 v1.2.16 4.4 每帧就是整图，
                # 组装器按本链路的 link_kind 建，拿到补丁形状会拒收而不是合并。
                matrix_frame = matrix_assembler.update(
                    usb_frame.payload,
                    sequence=usb_frame.sequence,
                    scan_time_us=usb_frame.timestamp_us,
                )
                if matrix_frame is not None:
                    if pressure_frame_buffer is not None:
                        pressure_frame_buffer.push(matrix_frame)
                    if pressure_buffer is not None:
                        pressure_buffer.push(matrix_frame.samples)
                        pressure_frame_count += 1
                continue
            if usb_frame.message_type != USB_TYPE_IMU_Q14:
                continue

            try:
                physical_quaternions = decode_imu_q14_payload(usb_frame.payload)
                quaternion_frame, present_mask = remap_physical_to_hand(
                    physical_quaternions,
                    usb_frame.valid_mask,
                    channel_to_hand,
                )
                # "Readable" is purely data-driven (quaternion is valid), so a
                # previously-broken IMU keeps being re-evaluated every frame and
                # is un-flagged the moment its data becomes readable again.
                readable = readable_imu_mask(physical_quaternions, channel_to_hand)
            except ValueError as exc:
                error_text = str(exc)
                if error_text != last_payload_error:
                    logger.error(f"[IMU] STM32 payload 不兼容: {error_text}")
                    last_payload_error = error_text
                continue

            # Raw pre-remap / pre-filter physical-channel view for the SDK.
            if physical_buffer is not None:
                physical_buffer.push((
                    physical_quaternions,
                    present_mask,
                    usb_frame.sequence,
                    int(time.time() * 1_000_000)))

            # Keep the exact axis conversion used by the 2.1 WebSocket path.
            for joint_id in range(16):
                quaternion_frame[joint_id] = correct_imu_quaternion_axes(
                    quaternion_frame[joint_id])

            arrival_s = time.time()
            filter_timestamp_s = device_clock.update(
                usb_frame.timestamp_us, arrival_s)
            # Device power-cycle / counter restart: the recovered IMU's
            # quaternions start over, so drop the stale filter state and
            # accumulated missing counters.  Otherwise an IMU that was absent
            # before the restart keeps its old ``absent_streak``/rejected state
            # and stays reported as missing even after its data recovers.
            if device_clock.consume_reset():
                stream_filter = QuaternionStreamFilter()
                absent_streak = np.zeros(16, dtype=np.int32)
                rejected_streak = np.zeros(16, dtype=np.int32)
                last_missing_ids = None
            filtered = stream_filter.update(
                quaternion_frame, readable, filter_timestamp_s)

            absent_streak = np.where(readable, 0, absent_streak + 1)
            rejected_streak = np.where(
                filtered.rejected_mask, rejected_streak + 1, 0)
            missing_ids = sorted(
                {
                    *(f"imu_{idx}" for idx in np.flatnonzero(absent_streak >= 3)),
                    *(f"imu_{idx}" for idx in np.flatnonzero(rejected_streak >= 3)),
                },
                key=lambda value: int(value.split("_")[1]),
            )
            if missing_ids != last_missing_ids:
                if missing_ids:
                    logger.warning(
                        f"IMU 流无效 {len(missing_ids)} 路: "
                        f"{missing_ids}")
                else:
                    logger.info("IMU 流已恢复: 全部 16 路就绪")
                if status_callback:
                    status_callback(missing_ids)
                last_missing_ids = missing_ids

            buffer.push(ImuMsg(
                sys_ticks=int(arrival_s * 1_000_000),
                imu_rotation=R.from_quat(filtered.quaternions),
                seq=n_frame,
                valid_mask=filtered.valid_mask,
                sensor_age_s=filtered.sensor_age_s,
                rejected_mask=filtered.rejected_mask,
                calibration_status=calibration_status,
            ))
            n_frame += 1

            if (time.time() - diag_t) >= 10.0:
                elapsed = time.time() - diag_t
                fps = (n_frame - diag_n_frame) / elapsed
                logger.info(
                    f"IMU USB CDC fps: {fps:.1f} | CRC错误={parser.crc_errors} "
                    f"| 丢弃字节={parser.discarded_bytes}")
                if pressure_buffer is not None:
                    pressure_fps = (
                        (pressure_frame_count - diag_pressure_count) / elapsed)
                    logger.info(f"Tactile USB CDC fps: {pressure_fps:.1f}")
                    diag_pressure_count = pressure_frame_count
                diag_n_frame = n_frame
                diag_t = time.time()

    if serial_handle is not None:
        try:
            serial_handle.close()
        except Exception:
            pass
    logger.info("[IMU] STM32 USB CDC 接收线程已退出")
