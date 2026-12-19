"""Two shared, contiguous FP32 batches. Only acknowledged rows reach the learner."""

import mmap
import os
from dataclasses import dataclass

import numpy as np

from .demand import context_size


@dataclass
class Batch:
    values: np.ndarray
    support: np.ndarray
    labels: np.ndarray
    records: tuple[dict, ...]

    def copy(self):
        return Batch(self.values.copy(), self.support.copy(), self.labels.copy(), self.records)

    def check(self, size, rows, width):
        """Read every received element from the consumer, including separate labels."""
        n = context_size(rows)
        dtype = np.int64 if self.records[0]["classes"] else np.float32
        totals = []
        for array, shape, kind in (
            (self.values, (size, rows, width), np.float32),
            (self.support, (size, n), dtype),
            (self.labels, (size, rows - n), dtype),
        ):
            if array.shape != shape or array.dtype != kind or not array.flags.c_contiguous:
                raise ValueError("invalid input layout")
            totals.append(float(array.sum(dtype=np.float64)))
        if not np.isfinite(totals).all():
            raise ValueError("nonfinite producer output")
        return tuple(totals)


class Slots:
    @staticmethod
    def size(count, rows, width):
        return 2 * count * rows * (4 * width + 8)

    def __init__(self, count, rows, width, *, fd=None):
        self.rows = rows
        self.width = width
        self.count = count
        self.context = context_size(rows)
        length = self.size(count, rows, width)
        self.stride = length // 2
        if fd is not None and os.fstat(fd).st_size != length:
            raise ValueError("incorrect shared bank size")
        self.memory = mmap.mmap(-1 if fd is None else fd, length)
        # Fault in the two banks once during cold setup, before fork.
        if fd is None:
            np.frombuffer(self.memory, np.uint8).fill(0)

    def _views(self, bank, classes):
        if self.memory is None or bank not in (0, 1):
            raise ValueError("invalid or closed staging bank")
        start = bank * self.stride
        x = np.ndarray((self.count, self.rows, self.width), np.float32, self.memory, start)
        dtype = np.int64 if classes else np.float32
        s = np.ndarray((self.count, self.context), dtype, self.memory, start + x.nbytes)
        y = np.ndarray(
            (self.count, self.rows - self.context), dtype, self.memory, start + x.nbytes + s.nbytes
        )
        return x, s, y

    def write(self, bank, i, example, classes):
        if not 0 <= i < self.count:
            raise ValueError("invalid batch offset")
        target = self._views(bank, classes)
        for array, a in zip(target, (example.values, example.support, example.labels), strict=True):
            out = array[i]
            if a.shape != out.shape or a.dtype != out.dtype:
                raise ValueError("unexpected producer output")
            np.copyto(out, a, casting="no")

    def view(self, bank, records):
        """Valid until the next grant for this bank. Take a copy for a longer lifetime."""
        m = len(records)
        if not 0 < m <= self.count or len({bool(r["classes"]) for r in records}) != 1:
            raise ValueError("incompatible batch")
        x, s, y = self._views(bank, records[0]["classes"])
        return Batch(x[:m], s[:m], y[:m], tuple(records))

    def close(self):
        # A previously returned view keeps its mmap alive through ndarray.base.
        self.memory = None
