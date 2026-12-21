"""Three durable checkpoint generations and explicit recovery of a damaged head."""

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import torch

from . import event_journal

# Three generations plus one free slot during an atomic replacement.
_NAMES = tuple(f"stage-{i}.pt" for i in range(4))


def _digest(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("invalid stage checkpoint file")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def latest(root, *, previous=False, older=False):
    if type(previous) is not bool or type(older) is not bool or (previous and older):
        raise ValueError("choose a single checkpoint generation")
    index = root / "latest.json"
    if index.is_symlink():
        raise ValueError("invalid stage checkpoint index")
    head = json.loads(index.read_bytes())
    entry = head.get("older") if older else head["previous" if previous else "current"]
    if not entry or entry["name"] not in _NAMES:
        raise ValueError("no requested stage checkpoint")
    path = root / entry["name"]
    if _digest(path) != entry["sha256"]:
        raise ValueError("stage checkpoint digest mismatch")
    return path, entry


def _check_finite(tree):
    if isinstance(tree, torch.Tensor):
        if not bool(torch.isfinite(tree).all()):
            raise ValueError("nonfinite state")
    elif isinstance(tree, float) and not math.isfinite(tree):
        raise ValueError("nonfinite state")
    elif isinstance(tree, dict):
        for value in tree.values():
            _check_finite(value)
    elif isinstance(tree, (tuple, list)):
        for value in tree:
            _check_finite(value)


def _parent(root, trainers):
    """Only explicit restoration of this exact index may replace a damaged head.

    Keep the named files untouched until the repaired manifest is durable.
    A healthy head retains its ordinary progress check.
    """
    index = root / "latest.json"
    tags = {getattr(t, "recovery_index", None) for t in trainers}
    if len(tags) != 1:
        raise ValueError("inconsistent checkpoint recovery")
    tag = tags.pop()
    if tag is not None and _digest(index) != tag[0]:
        raise ValueError("checkpoint index changed since recovery")
    if not index.exists():
        if any(root.glob("stage-*.pt")):
            raise ValueError("unrecognized previous stage files")
        return None, set()
    head = json.loads(index.read_bytes())
    current, previous = head["current"], head["previous"]
    older = head.get("older")
    names = {e["name"] for e in (current, previous, older) if e}
    if (
        not current
        or not names <= set(_NAMES)
        or len(names) != 1 + bool(previous) + bool(older)
        or (older and not previous)
    ):
        raise ValueError("invalid checkpoint slots")
    if tag is not None:
        _, recovered = latest(root, previous=not tag[1], older=tag[1])
        if current["identity"] != recovered["identity"]:
            raise ValueError("checkpoint recovery identity changed")
        if tag[1]:
            # The operator explicitly chose the third slot after both newer ones failed.
            _require_damaged_heads(root)
            return recovered, names
        path = root / current["name"]
        if path.is_symlink():
            raise ValueError("invalid stage checkpoint file")
        if not path.exists() or _digest(path) != current["sha256"]:
            return recovered, names
        # A readable parameter file alone is insufficient. A journal that
        # no longer verifies also disqualifies this head from being a parent.
        try:
            _load(root, previous=False)
        except ValueError:
            return recovered, names
        return current, names
    return latest(root)[1], names


def _commit(root, state, trainers):
    _check_finite(state)
    identity, step, cursor = state["identity"], state["step"], state["cursor"]
    root.mkdir(exist_ok=True, parents=True)
    index = root / "latest.json"
    if root.is_symlink() or index.is_symlink():
        raise ValueError("invalid checkpoint root")
    active, occupied = _parent(root, trainers)
    if active and (
        active["identity"] != identity or step <= active["step"] or cursor <= active["cursor"]
    ):
        raise ValueError("checkpoint identity changed or progress reversed")
    name = next(n for n in _NAMES if n not in occupied)
    older = None
    if active:
        head = json.loads(index.read_bytes())
        if active == head["current"]:
            older = head["previous"]
        elif active == head["previous"]:
            older = head.get("older")
        if older and (
            older["identity"] != identity
            or older["step"] >= active["step"]
            or older["cursor"] >= active["cursor"]
        ):
            raise ValueError("unmatched older checkpoint")
    with tempfile.TemporaryDirectory(dir=root) as work:
        new = Path(work) / name
        with new.open("xb") as file:
            torch.save(state, file)
            file.flush()
            os.fsync(file.fileno())
        entry = dict(name=name, sha256=_digest(new), identity=identity, step=step, cursor=cursor)
        manifest = Path(work) / "latest.json"
        with manifest.open("x") as file:
            json.dump(dict(current=entry, previous=active, older=older), file, allow_nan=False)
            file.flush()
            os.fsync(file.fileno())
        new.replace(root / name)
        _sync(root)
        manifest.replace(index)
        _sync(root)
    # A recovered, damaged head is evidence of the failure. Only retire the
    # verified third generation after an ordinary forward commit.
    if active and active == head["current"] and (retired := head.get("older")):
        path = root / retired["name"]
        if path.is_file() and not path.is_symlink() and _digest(path) == retired["sha256"]:
            path.unlink()
            _sync(root)
    for trainer in trainers:
        trainer.recovery_index = None
    return entry


def _sync(root):
    fd = os.open(root, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _load(root, *, previous, older=False):
    path, entry = latest(root, previous=previous, older=older)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if any(entry[k] != state[k] for k in ("identity", "step", "cursor")):
        raise ValueError("checkpoint identity mismatch")
    if state.get("journal") is not None:
        event_journal.verify(root, state["journal"])
    _check_finite(state)
    return state


def _require_damaged_heads(root):
    for previous in (False, True):
        try:
            _load(root, previous=previous)
        except ValueError:
            continue
        raise ValueError("use a newer intact recovery checkpoint")


def _recovery(root, previous, older):
    if previous and older:
        raise ValueError("choose a single checkpoint generation")
    if older:
        _require_damaged_heads(root)
    if previous or older:
        return _digest(root / "latest.json"), older
    return None
