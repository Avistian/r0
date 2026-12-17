"""Conservative, context-only screen for new synthetic mixture runs."""

import hashlib
import io
import json

import numpy as np


def screen(values, tags, strings, targets, context, classification):
    """Use only the original context. Never adapt the screen to the query labels."""
    n = len(targets)
    if not 1 <= context <= n or values.shape != tags.shape or len(values) != n:
        raise ValueError("invalid context for training screen")
    # Classification sampling preserves every class seen in the full context.
    # Regression takes a prefix. Check that the shortest stage has signal.
    support = targets if classification else targets[:context]
    if np.unique(np.asarray(support, dtype=np.float32)).size < 2:
        return "constant_target"
    y = np.asarray(targets, dtype=np.float64)
    # Check the numeric values and decoded categorical strings, never their
    # storage indices. Missing values cannot be a complete target copy.
    numeric = (tags == 1).all(0)
    if np.any((values[:, numeric] == y[:, None]).all(0)):
        return "target_copy"
    for j in np.flatnonzero((tags == 3).all(0)):
        decoded = np.asarray(strings)[values[:, j].astype(np.intp)]
        if np.array_equal(decoded, np.asarray(targets, dtype=str)):
            return "target_copy"
    return None


def inspect(root, row, context):
    path = root / row["arm"] / "pool/ready" / (row["identity"] + ".npz")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError("changed synthetic table")
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].tobytes())
        n = meta["context_count"]
        if (meta["episode_id"], n, meta["task_type"]) != (row["identity"], 3072, row["task_type"]):
            raise ValueError("unexpected training screen input")
        return screen(
            archive["values"][:n],
            archive["tags"][:n],
            meta["strings"],
            meta["context_targets"],
            context,
            bool(meta["classes"]),
        )
