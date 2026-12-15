"""Desktop Parquet writer. Keep the same typed columns as source recordings."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


WRITE_ERRORS = (pa.ArrowException, ValueError)
_TYPES = {int: pa.int64(), np.float32: pa.float32(), bool: pa.bool_(), str: pa.string()}


def write_batch(destination, rows, columns):
    arrays = {}
    for name, kind, width in columns:
        values = [row[name] for row in rows]
        if width is None:
            array = pa.array(values, type=_TYPES[kind], from_pandas=False)
        else:
            flat = np.stack(values).reshape(-1)
            data = pa.array(flat, type=_TYPES[kind], from_pandas=False)
            array = pa.FixedSizeListArray.from_arrays(data, width)
        arrays[name] = array
    pq.write_table(pa.table(arrays), destination, compression="zstd", write_statistics=True)


def merge_parts(destination, sources, batch_size):
    """Stream the prefix and staged parts in recorder order, closing before replace."""
    schema = pq.read_schema(sources[0])
    with pq.ParquetWriter(destination, schema, compression="zstd", write_statistics=True) as writer:
        for path in sources:
            with pq.ParquetFile(path) as source:
                for batch in source.iter_batches(batch_size=batch_size):
                    writer.write_batch(batch)
