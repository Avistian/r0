"""Retain one anomalous synthetic example per check, exactly as received by the learner."""

import json

import numpy as np
from graph_supply import input_replay, transport

from . import targets

FILE = "synthetic-tail.npz"


class Worst:
    """Only the loader thread writes. A row is copied while its page is leased."""

    def __init__(self):
        self.example = None
        self.maximum = targets.BOUND
        self.batch_sha = None

    def observe(self, batch, stats):
        if not stats or stats["max_abs_z"] <= self.maximum:
            return
        addresses = [r["address"] for r in batch.records]
        where = addresses.index(stats["max_address"])
        self.maximum = stats["max_abs_z"]
        self.batch_sha = input_replay.digest(batch)
        section = slice(where, where + 1)
        self.example = transport.Batch(
            batch.values[section].copy(),
            batch.support[section].copy(),
            batch.labels[section].copy(),
            (dict(batch.records[where]),),
        )

    def save(self, folder):
        b = self.example
        if b is None:
            return None
        row = dict(
            sha256=input_replay.digest(b),
            batch_sha256=self.batch_sha,
            count=1,
            max_abs_z=self.maximum,
        )
        with (folder / FILE).open("xb") as f:
            np.savez(
                f,
                values=b.values,
                support=b.support,
                labels=b.labels,
                record=json.dumps(b.records[0], allow_nan=False),
            )
        restore(folder, row)
        return row


def restore(folder, row):
    """Require the independent receipt. Never substitute regeneration on another host."""
    if row["count"] != 1 or (folder / FILE).stat().st_size > 128 << 20:
        raise ValueError("invalid synthetic evidence size")
    with np.load(folder / FILE, allow_pickle=False) as data:
        example = transport.Batch(
            data["values"], data["support"], data["labels"], (json.loads(data["record"].item()),)
        )
    input_replay.digest(example, expected=row["sha256"])
    _, stats = targets.prepare(example)
    if not stats or stats["max_abs_z"] != row["max_abs_z"] or row["max_abs_z"] <= targets.BOUND:
        raise ValueError("wrong target maximum")
    return example
