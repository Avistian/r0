"""Lossless category recovery and context-only missingness for selected synthetic tables."""

import hashlib
import io
import json
from dataclasses import asdict

import numpy as np
from mixture367 import coverage_policy as policy
from mixture367 import training_windows
from mixture367.context_screen import screen
from mixture367.pilot_context import active_vocabulary
from walkthrough_inputs import numeric

from r0.modules import delivery

RECOVER = ("native", "history", "nine-wide")
N = policy.N


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def decode(raw):
    return delivery.read_compact_episode(io.BytesIO(raw))


def decoded_x(episode):
    v = episode.view
    return numeric(v.values, v.tags, v.strings, [f.kind == "categorical" for f in v.features])


def positions(v, arm, mask):
    declared = [f.kind == "categorical" for f in v.features]
    if arm not in RECOVER:
        if mask is not None:
            raise ValueError("unexpected category origin for typed input")
        return declared
    if (
        not isinstance(mask, str)
        or len(mask) != len(v.features)
        or set(mask) - {"C", "N"}
        or any(declared)
        or v.strings
    ):
        raise ValueError("unexpected category origin")
    return [k == "C" for k in mask]


def recover(values, tags, categorical):
    """Retain the exact delivered values as names. Append query-only levels last."""
    levels = {}
    groups = [slice(0, N), slice(N, None)]
    cols = np.flatnonzero(categorical)
    for group in groups:
        a = values[group, :]
        b = tags[group, :]
        sub = a[:, cols]
        keep = b[:, cols] != 0
        if not np.all(b[:, cols][keep] == 1):
            raise ValueError("unexpected original tag")
        unique, ids = np.unique(sub[keep], return_inverse=True)
        codes = np.array([levels.setdefault(str(float(x)), len(levels)) for x in unique])
        sub[keep] = codes[ids]
        a[:, cols] = sub
        b[:, cols] = np.where(keep, 3, 0)
    return list(levels)


def missing(x, categorical, corruption):
    if corruption is None:
        return np.isnan(x)
    mode, rate, seed = corruption
    if mode == "conditional" and np.isnan(x).any():
        raise ValueError("the conditioning feature must be observed")
    observed = policy.mask(np.nan_to_num(x, nan=0.0), categorical, mode, rate, seed)
    return np.isnan(x) | np.isnan(observed)


def check(before, after, recovered, categorical, mask):
    left, right = recovered.view, after.view
    expected = [f.kind == "categorical" for f in right.features]
    if (
        before.source_task_id != after.source_task_id
        or after.episode_id == before.episode_id
        or left.row_ids != right.row_ids
        or left.context_count != right.context_count
        or left.task_type != right.task_type
        or left.classes != right.classes
        or expected != categorical
        or before.view.context_targets != right.context_targets
        or before.query_targets != after.query_targets
        or not np.array_equal(mask, right.tags == 0)
    ):
        raise ValueError("changed row, schema, label or missingness")
    original, actual = decoded_x(before), decoded_x(after)
    if np.any(np.isnan(original) & ~mask) or not np.array_equal(original[~mask], actual[~mask]):
        raise ValueError("changed nonmissing value")


def transform(raw, row, mask=None, *, corruption=None):
    if sha(raw) != row["sha256"]:
        raise ValueError("different source digest")
    source = decode(raw)
    orig = source.view
    if (
        source.episode_id != row["identity"]
        or orig.context_count != N
        or orig.values.shape != (4096, row["active"])
        or orig.task_type != row["task_type"]
    ):
        raise ValueError("unexpected source metadata")
    arm = row.get("arm")
    categorical = positions(orig, arm, mask)
    recovered = active_vocabulary(source) if arm in RECOVER else source
    view = recovered.view
    if view.task_type != row.get("effective", row["task_type"]) or (
        view.classes and set(view.classes) != set(view.context_targets)
    ):
        raise ValueError("wrong active vocabulary")
    hidden = missing(decoded_x(source), categorical, corruption)
    values = view.values.copy()
    tags = view.tags.copy()
    tags[hidden] = 0
    values[hidden] = 0
    strings = recover(values, tags, categorical) if mask is not None else list(view.strings)
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].tobytes())
    features = [asdict(f) for f in view.features]
    for j in np.flatnonzero(categorical):
        features[j]["kind"] = "categorical"
    key = ["matched-table-v1", row["sha256"], row["source_sha256"], mask, corruption]
    metadata.update(
        episode_id=sha(json.dumps(key, separators=(",", ":"), allow_nan=False).encode()),
        features=features,
        strings=strings,
        task_type=view.task_type,
        classes=view.classes,
        class_provenance=view.class_provenance,
    )
    out = io.BytesIO()
    encoded = np.frombuffer(json.dumps(metadata, allow_nan=False).encode(), dtype=np.uint8)
    np.savez(out, values=values, tags=tags, metadata=encoded)
    payload = out.getvalue()
    check(source, decode(payload), recovered, categorical, hidden)
    return payload


def reason(episode, *, masked=False):
    """Screen the labeled context only, including each actual support."""
    view = episode.view
    x = decoded_x(episode)[:N]
    y = np.asarray(view.context_targets)
    if view.classes:
        y = np.asarray([view.classes.index(v) for v in view.context_targets])
    if not np.isfinite(x).any(0).all() or np.any(np.nanmin(x, 0) == np.nanmax(x, 0)):
        return "constant"
    if masked:
        cat = [f.kind == "categorical" for f in view.features]
        if not np.isnan(x).any() or (any(cat) and not np.isnan(x[:, cat]).any()):
            return "missingness_absent"
    if not policy.diverse(x, y, len(view.classes)):
        return "repeated"
    args = (view.values[:N], view.tags[:N], view.strings, view.context_targets)
    problem = screen(*args, 768, bool(view.classes), aliases=True)
    return problem or training_windows.inspect(*args, view.classes, screen)
