"""Conservative, context-only screen for new synthetic mixture runs."""

import hashlib
import io
import json
from contextlib import contextmanager

import numpy as np


def recoded(values, tags, strings, y, classification):
    """Report only complete relations. Candidates are defined on context, never on a query."""
    numeric = (tags == 1).all(0)
    if classification:
        labels, first, ids = np.unique(y, return_index=True, return_inverse=True)
        for j in np.flatnonzero(numeric | (tags == 3).all(0)):
            column = values[:, j]
            if not numeric[j]:
                column = np.asarray(strings)[column.astype(np.intp)]
            codes = column[first]
            if len(np.unique(codes)) == len(labels) and np.array_equal(codes[ids], column):
                return "class_recode"
    else:
        lo, hi = int(y.argmin()), int(y.argmax())
        # Constant contexts were already rejected. Align extremes, including negative slopes.
        scale = (y - y[lo]) / (y[hi] - y[lo])
        x = values[:, numeric].astype(np.float64, copy=False)
        delta = x[hi] - x[lo]
        candidates = np.flatnonzero(delta != 0)
        # Reject unlikely candidates cheaply before the full-column proof.
        for rows in (slice(None, None, 31), slice(None)):
            if not len(candidates):
                break
            scaled = (x[rows][:, candidates] - x[lo, candidates]) / delta[candidates]
            ok = np.abs(scaled - scale[rows, None]) <= 1e-6
            candidates = candidates[ok.all(0)]
        if len(candidates):
            return "affine_recode"
    return None


def screen(values, tags, strings, targets, context, classification, *, aliases=False):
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
    return recoded(values, tags, strings, y, classification) if aliases else None


@contextmanager
def archive_for(root, row):
    path = root / row["arm"] / "pool/ready" / (row["identity"] + ".npz")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError("changed synthetic table")
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].tobytes())
        n = meta["context_count"]
        if (meta["episode_id"], n, meta["task_type"]) != (row["identity"], 3072, row["task_type"]):
            raise ValueError("unexpected training screen input")
        yield archive, meta


def class_count(root, row):
    """Mirror episode vocabulary selection without reading query labels."""
    if row["task_type"] == "regression":
        return 0
    with archive_for(root, row) as (_, meta):
        if row["arm"] == "equal-weight":
            return len(meta["classes"])
        return len(set(meta["context_targets"]))


def support_indices(targets, classes, context):
    """Match the learner's prefix, retaining a representative of every observed class."""
    if not 0 < context <= len(targets):
        raise ValueError("invalid training support")
    observed = set(targets) if classes else set()
    keep = {targets.index(k) for k in classes if k in observed}
    if context < len(keep):
        raise ValueError("context is smaller than the class vocabulary")
    for i in range(context):
        if len(keep) == context:
            break
        keep.add(i)
    return sorted(keep)


def inspect(root, row, context, *, aliases=False, supports=(), windows=False):
    with archive_for(root, row) as (archive, meta):
        n = meta["context_count"]
        values = archive["values"][:n]
        tags = archive["tags"][:n]
        labels, classes = meta["context_targets"], meta["classes"]
        strings = meta["strings"]
        reason = screen(values, tags, strings, labels, context, bool(classes), aliases=aliases)
        if reason:
            return reason
        if windows:
            from . import training_windows

            return training_windows.inspect(values, tags, strings, labels, classes, screen)
        for size in supports:
            if size == n:
                continue
            rows = support_indices(labels, classes, size)
            reason = screen(
                values[rows],
                tags[rows],
                strings,
                [labels[i] for i in rows],
                size,
                bool(classes),
                aliases=aliases,
            )
            if reason:
                return "support_" + reason
        return None
