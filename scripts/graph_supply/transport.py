"""One FP32 output slot per CPU producer, with explicit learner ownership on read."""

import mmap
from dataclasses import dataclass

import numpy as np

from .demand import context_size


@dataclass
class Batch:
    values: np.ndarray
    support: np.ndarray
    labels: np.ndarray
    records: tuple[dict, ...]


class Slots:
    def __init__(self, count, rows, width):
        self.rows = rows
        self.width = width
        self.context = context_size(rows)
        self.stride = rows * (4 * width + 8)
        self.memory = mmap.mmap(-1, self.stride * count)

    def _views(self, i, classes):
        start = i * self.stride
        x = np.ndarray((self.rows, self.width), np.float32, self.memory, start)
        y = np.ndarray(
            (self.rows,), np.int64 if classes else np.float32, self.memory, start + x.nbytes
        )
        return x, y[: self.context], y[self.context :]

    def write(self, i, example, classes):
        target = self._views(i, classes)
        for out, a in zip(target, (example.values, example.support, example.labels), strict=True):
            if a.shape != out.shape or a.dtype != out.dtype:
                raise ValueError("unexpected producer output")
            np.copyto(out, a, casting="no")

    def read(self, indices, records, *, out=None):
        """The copies finish before the producer can reuse a slot."""
        if (
            not indices
            or len(set(indices)) != len(indices)
            or len(indices) != len(records)
            or len({bool(r["classes"]) for r in records}) != 1
        ):
            raise ValueError("incompatible batch")
        arrays = [self._views(i, r["classes"]) for i, r in zip(indices, records, strict=True)]

        def copy(parts, buffer):
            if buffer is not None and (
                buffer.shape != (len(parts), *parts[0].shape) or buffer.dtype != parts[0].dtype
            ):
                buffer = None
            return np.stack(parts, out=buffer, casting="no")

        reuse = (out.values, out.support, out.labels) if out is not None else (None,) * 3
        x, s, y = (
            copy(parts, buffer)
            for parts, buffer in zip(zip(*arrays, strict=True), reuse, strict=True)
        )
        return Batch(x, s, y, tuple(records))

    def close(self):
        self.memory.close()
