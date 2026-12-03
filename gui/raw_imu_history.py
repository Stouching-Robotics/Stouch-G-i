"""Bounded physical IMU packet history shared by a hand worker and its viewer."""

from __future__ import annotations

import multiprocessing

import numpy as np

from common.types import RawImuFrame


RAW_IMU_SAMPLE_DTYPE = np.dtype([
    ("sequence", np.uint64),
    ("device_timestamp_us", np.uint64),
    ("host_timestamp_us", np.uint64),
    ("connection_generation", np.uint64),
    ("quaternions_xyzw", np.float64, (16, 4)),
    ("present_mask", np.bool_, (16,)),
    ("valid_mask", np.bool_, (16,)),
    ("mag_ready", np.bool_),
], align=True)


class RawImuHistory:
    """One hand's packet history in arrival order, shared across spawn.

    Each row holds a decoded Q14 packet in physical channel order. Plot device
    time within each connection generation and use host time to align hands.
    A reconnect keeps earlier rows until they age out and changes the generation.
    """

    def __init__(self, capacity: int = 2048, *, context=None):
        if capacity < 1:
            raise ValueError("raw IMU history capacity must be positive")
        self._capacity = capacity
        ctx = context if context is not None else multiprocessing.get_context()
        self._storage = ctx.RawArray("B", capacity * RAW_IMU_SAMPLE_DTYPE.itemsize)
        self._written = ctx.RawValue("Q", 0)
        self._lock = ctx.Lock()

    def append(self, frame: RawImuFrame) -> None:
        """Copy one packet from the link reader into the ring."""
        rows = np.frombuffer(self._storage, dtype=RAW_IMU_SAMPLE_DTYPE)
        with self._lock:
            rows[self._written.value % self._capacity] = (
                frame.sequence, frame.device_timestamp_us, frame.host_timestamp_us,
                frame.connection_generation or 0, frame.quaternions_xyzw,
                frame.present_mask, frame.valid_mask, frame.mag_ready,
            )
            self._written.value += 1

    def read_since(self, cursor: int):
        """Return the new cursor and any retained packets written after the last read.

        The GUI can retry a busy writer next refresh. It never waits on a
        process that may have stopped while holding the lock.
        """
        if not self._lock.acquire(False):
            return cursor, np.empty(0, dtype=RAW_IMU_SAMPLE_DTYPE)
        try:
            written = self._written.value
            count = min(written - cursor, self._capacity)
            rows = np.frombuffer(self._storage, dtype=RAW_IMU_SAMPLE_DTYPE)
            start = (written - count) % self._capacity
            first = min(count, self._capacity - start)
            batch = np.empty(count, dtype=RAW_IMU_SAMPLE_DTYPE)
            batch[:first] = rows[start:start + first]
            batch[first:] = rows[:count - first]
            return written, batch
        finally:
            self._lock.release()
