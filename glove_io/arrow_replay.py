"""Read projected pages from a Parquet recording with PyArrow."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Iterator, Sequence
from io import BytesIO
from itertools import accumulate
from operator import index
from pathlib import Path
from threading import Lock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def _arrow_indices(rows: np.ndarray) -> pa.Array:
    indices = np.ascontiguousarray(rows, dtype=np.int64)
    return pa.Array.from_buffers(pa.int64(), len(indices), [None, pa.py_buffer(indices)])


def _column_values(column: pa.Array) -> np.ndarray | list:
    values = column
    shape = [len(column)]
    while pa.types.is_fixed_size_list(values.type) and not values.null_count:
        width = values.type.list_size
        shape.append(width)
        values = values.values.slice(values.offset * width, len(values) * width)

    # Older recordings can encode a pair of flags as a variable-length list.
    if (values is column and len(column) and not column.null_count
            and (pa.types.is_list(column.type) or pa.types.is_large_list(column.type))
            and pa.types.is_boolean(column.type.value_type)):
        offsets = column.offsets.to_numpy()
        if np.all(np.diff(offsets) == 2):
            shape.append(2)
            values = column.values.slice(int(offsets[0]), len(column) * 2)

    if not values.null_count:
        if pa.types.is_boolean(values.type):
            return values.cast(pa.uint8()).to_numpy().view(np.bool_).reshape(shape)
        if pa.types.is_integer(values.type) or pa.types.is_floating(values.type):
            return values.to_numpy().reshape(shape)
    return column.to_pylist()


class ReplayFile:
    """Read physical Parquet rows, optionally through a caller-supplied ordering."""

    def __init__(self, path: Path | str):
        self._path = Path(path).absolute()
        with pq.ParquetFile(self._path) as parquet:
            self._schema = parquet.schema_arrow
            self._metadata = parquet.metadata
            leaf_paths = parquet.reader.column_paths
        self.columns: set[str] = set(self._schema.names)

        metadata = self._metadata
        self.count: int = metadata.num_rows
        self._row_offsets = tuple(accumulate(
            (metadata.row_group(i).num_rows for i in range(metadata.num_row_groups)),
            initial=0,
        ))
        self._leaf_columns: dict[str, list[int]] = {name: [] for name in self._schema.names}
        # Column paths preserve the distinction between ["a.b"] and ["a", "b"].
        for leaf, path_parts in enumerate(leaf_paths):
            self._leaf_columns[path_parts[0]].append(leaf)
        self._nullable_metadata: pq.FileMetaData | None = None
        self._cache_lock = Lock()
        self._cached_group = None
        self._cached_columns: dict[str, pa.ChunkedArray] = {}

    def read(
        self,
        fields: Iterable[str] | str | None = None,
        start: int = 0,
        length: int | None = None,
        *,
        order: np.ndarray | Sequence[int] | None = None,
    ) -> dict[str, np.ndarray | list]:
        """Read literal top-level fields and apply the nonnegative page to order.

        Rows beyond the end produce an empty page. Integer indices in order
        refer to physical rows, and only the requested page of indices is read.
        """
        if fields is None:
            fields = self._schema.names
        elif isinstance(fields, str):
            fields = [fields]
        names = list(dict.fromkeys(fields))
        for name in names:
            if name not in self.columns:
                raise KeyError(name)
        start = index(start)
        length = None if length is None else index(length)
        if start < 0 or (length is not None and length < 0):
            raise ValueError("start and length must be nonnegative")
        stop = None if length is None else start + length

        restore = None
        if order is None:
            stop = self.count if stop is None else min(stop, self.count)
            pages = self._physical_pages(start, stop)
        else:
            rows = np.asarray(order)
            if rows.ndim != 1 or (rows.size and rows.dtype.kind not in "iu"):
                raise ValueError("order must be a one-dimensional integer array")
            rows = rows[start:stop]
            if np.any(rows < 0) or np.any(rows >= self.count):
                raise IndexError("order contains a physical row index out of range")
            if np.any(rows[1:] < rows[:-1]):
                sorter = np.argsort(rows, kind="stable")
                restore = np.empty_like(sorter)
                restore[sorter] = np.arange(len(sorter))
                rows = rows[sorter]
            pages = self._ordered_pages(rows)

        if not names:
            return {}
        chunks: dict[str, list[pa.Array]] = {name: [] for name in names}
        for group, offset, size, take in pages:
            columns = self._read_group(group, names)
            for name, column in zip(names, columns):
                column = column.slice(offset, size)
                if take is not None:
                    column = column.take(take)
                chunks[name].extend(column.chunks)

        result = {}
        restore_indices = _arrow_indices(restore) if restore is not None else None
        for name, parts in chunks.items():
            if not parts:
                column = pa.nulls(0, type=self._schema.field(name).type)
            else:
                column = parts[0] if len(parts) == 1 else pa.concat_arrays(parts)
                if restore_indices is not None:
                    column = column.take(restore_indices)
            result[name] = _column_values(column)
        return result

    def _physical_pages(
        self, start: int, stop: int,
    ) -> Iterator[tuple[int, int, int, pa.Array | None]]:
        if start >= stop:
            return
        offsets = self._row_offsets
        first = bisect_right(offsets, start) - 1
        for group in range(first, bisect_right(offsets, stop - 1)):
            lower = max(start, offsets[group])
            upper = min(stop, offsets[group + 1])
            if lower < upper:
                yield group, lower - offsets[group], upper - lower, None

    def _ordered_pages(
        self, rows: np.ndarray,
    ) -> Iterator[tuple[int, int, int, pa.Array | None]]:
        if not rows.size:
            return
        rows = rows.astype(np.int64, copy=False)
        groups = np.searchsorted(self._row_offsets, rows, side="right") - 1
        group_ids, starts = np.unique(groups, return_index=True)
        for group, group_rows in zip(group_ids, np.split(rows, starts[1:])):
            first, last = int(group_rows[0]), int(group_rows[-1])
            size = last - first + 1
            take = None
            if size != len(group_rows) or np.any(np.diff(group_rows) != 1):
                take = _arrow_indices(group_rows - first)
            yield int(group), first - self._row_offsets[group], size, take

    def release_cache(self):
        """Drop decoded buffers when playback leaves this recording chunk."""
        with self._cache_lock:
            self._cached_columns.clear()
            self._cached_group = None

    def _read_group(self, group: int, names: list[str]) -> list[pa.ChunkedArray]:
        # Keep one group's decoded columns. Pages within a large single group
        # reuse the buffers even though the Parquet file has already been closed.
        with self._cache_lock:
            if self._cached_group != group:
                self._cached_group = group
                self._cached_columns.clear()
            missing = [name for name in names if name not in self._cached_columns]
            if missing:
                table = self._load_group(group, missing)
                for name in missing:
                    column = table[name]
                    expected = self._schema.field(name).type
                    self._cached_columns[name] = (
                        column if column.type == expected else column.cast(expected)
                    )
            return [self._cached_columns[name] for name in names]

    def _load_group(self, group: int, names: list[str]) -> pa.Table:
        leaves = [leaf for name in names for leaf in self._leaf_columns[name]]
        with pa.OSFile(str(self._path), "rb") as source:
            try:
                with pq.ParquetFile(source, metadata=self._metadata) as parquet:
                    return parquet.reader.read_row_group(group, column_indices=leaves)
            except pa.ArrowInvalid as error:
                # Arrow 18.1 can reject null lists when restoring the embedded
                # fixed width. Read physical lists and restore their type after.
                if "Expected all lists to be of size=" not in str(error):
                    raise
            if self._nullable_metadata is None:
                footer = BytesIO()
                pq.write_metadata(
                    self._schema.remove_metadata(), footer, store_schema=False,
                    metadata_collector=[self._metadata],
                )
                footer.seek(0)
                self._nullable_metadata = pq.read_metadata(footer)
            with pq.ParquetFile(source, metadata=self._nullable_metadata) as parquet:
                return parquet.reader.read_row_group(group, column_indices=leaves)
