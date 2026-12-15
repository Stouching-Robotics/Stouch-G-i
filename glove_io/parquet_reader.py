"""Column-projected Parquet reads for desktop and developer replay."""
from __future__ import annotations

from pathlib import Path

import numpy as np

# The desktop bundle excludes Polars.
try:
    import polars as pl
except ModuleNotFoundError as exc:
    if exc.name != "polars":
        raise
    import pyarrow as pa
    from glove_io.arrow_replay import ReplayFile as _Reader

    PARQUET_ERRORS = (OSError, ValueError, pa.ArrowException)
else:
    PARQUET_ERRORS = (OSError, ValueError, pl.exceptions.PolarsError)

    class _Reader:
        def __init__(self, path):
            self._rows = pl.scan_parquet(path, glob=False, hive_partitioning=False)
            self.columns = set(self._rows.collect_schema().names())
            self.count = self._rows.select(pl.len()).collect().item()

        def release_cache(self):
            """The lazy Polars reader does not retain decoded row groups."""

        def read(self, fields=None, start=0, length=None, *, order=None):
            names = ([fields] if isinstance(fields, str) else
                     list(self.columns if fields is None else fields))
            if not names:
                return {}
            rows = self._rows.select(names)
            if order is None:
                data = rows.slice(start, length).collect()
            else:
                indices = order[start:] if length is None else order[start:start + length]
                data = rows.select(pl.all().gather(indices)).collect()
            result = {}
            for series in data.iter_columns():
                nested = series.dtype.is_nested()
                dense = isinstance(series.dtype, pl.Array) and not series.null_count()
                nullable_index = series.name == "frame_index" and series.null_count()
                as_list = nullable_index or (nested and not dense)
                result[series.name] = series.to_list() if as_list else series.to_numpy()
            return result


def _signature(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ino


def frame_array(value, shape):
    """Decode a row, retaining valid hands when another nested hand is null."""
    if value is None:
        return None
    try:
        return np.asarray(value, dtype=np.float32).reshape(shape).copy()
    except (TypeError, ValueError):
        pass
    if len(shape) < 2:
        return None
    try:
        if len(value) != shape[0]:
            return None
    except TypeError:
        return None
    result = np.full(shape, np.nan, dtype=np.float32)
    for slot, part in enumerate(value):
        if part is None:
            continue
        try:
            result[slot] = np.asarray(part, dtype=np.float32).reshape(shape[1:])
        except (TypeError, ValueError):
            continue
    return result


def array_column(values, shape):
    try:
        return np.asarray(values, dtype=np.float32).reshape(len(values), *shape)
    except (TypeError, ValueError):
        output = np.full((len(values), *shape), np.nan, dtype=np.float32)
        for index, value in enumerate(values):
            decoded = frame_array(value, shape)
            if decoded is not None:
                output[index] = decoded
        return output


class ReplayFile:
    """Keep the indexed row range stable when save replaces a live recording."""

    def __init__(self, path):
        self._path = Path(path).absolute()
        self._signature = _signature(self._path)
        self._reader = _Reader(self._path)
        self.columns = self._reader.columns
        self.count = self._reader.count
        self._offset = 0

    def release_cache(self):
        self._reader.release_cache()

    def read(self, fields=None, start=0, length=None, *, order=None, published=None):
        """Pass (merged_path, row_offset) as published for a staged part."""
        if order is None:
            remaining = max(0, self.count - start)
            length = remaining if length is None else min(remaining, length)
        try:
            return self._read_page(fields, start, length, order)
        except PARQUET_ERRORS:
            if published is None or self._path.is_file():
                raise
        # A saved part now occupies a fixed range in the merged file.
        path, offset = published
        self._replace_reader(Path(path).absolute(), offset)
        return self._read_page(fields, start, length, order)

    def _replace_reader(self, path, offset):
        signature = _signature(path)
        reader = _Reader(path)
        if reader.columns != self.columns or reader.count < offset + self.count:
            raise ValueError("Recording changed during playback")
        self._path, self._offset = path, offset
        self._reader, self._signature = reader, signature

    def _read_page(self, fields, start, length, order):
        if _signature(self._path) != self._signature:
            # Both engines cache footer offsets that change on atomic replace.
            self._replace_reader(self._path, self._offset)
        if order is None:
            start += self._offset
        elif self._offset:
            stop = None if length is None else start + length
            order = np.asarray(order[start:stop], dtype=np.int64) + self._offset
            start = 0
        return self._reader.read(fields, start, length, order=order)
