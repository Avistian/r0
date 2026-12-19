"""Bounded local checkpoint generations and a separate record of each training attempt."""

import hashlib
import json
import os
import shutil
import tempfile
import uuid
from pathlib import Path


def digest(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("invalid checkpoint file")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def home(run):
    # Keep temporary generations out of the flat provider evidence directory.
    root = run.parent / ("." + run.name + ".training")
    if run.is_symlink() or root.is_symlink() or not run.is_dir():
        raise ValueError("unexpected training directory")
    return root


def atomic(path, data, *, scratch=None):
    with tempfile.TemporaryDirectory(dir=scratch or path.parent) as tmp:
        pending = Path(tmp) / path.name
        pending.write_bytes(json.dumps(data, allow_nan=False).encode())
        pending.replace(path)


def index(root):
    current = root / "current.json"
    if not current.exists():
        return None
    data = json.loads(current.read_bytes())
    if data["slot"] not in ("0", "1") or set(data["files"]) not in (
        {"checkpoint.pt"},
        {"checkpoint.pt", "metrics.jsonl"},
    ):
        raise ValueError("unexpected checkpoint generation")
    return data


def previous(run):
    root = home(run)
    current = index(root)
    if current is None:
        raise ValueError("no checkpoint generation")
    return root / ("1" if current["slot"] == "0" else "0")


def install(run, record):
    root = home(run)
    slot = root / record["slot"]
    if slot.is_symlink():
        raise ValueError("invalid checkpoint slot")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        for name in record["files"]:
            src = slot / name
            dest = run / name
            if dest.is_symlink():
                raise ValueError("unexpected checkpoint link")
            if dest.exists() and dest.samefile(src):
                continue
            link = Path(tmp) / name
            os.link(src, link)
            link.replace(dest)
    if "measurement" in record:
        atomic(run / "measurement.json", record["measurement"], scratch=root)
    atomic(root / "installed.json", record["generation"])


def recover(run):
    """Finish an interrupted install, even if a previous recovery was itself interrupted."""
    root = home(run)
    record = index(root)
    if record is None:
        return
    marker = root / "installed.json"
    if marker.is_file() and json.loads(marker.read_bytes()) == record["generation"]:
        return
    slot = root / record["slot"]
    if slot.is_symlink() or any(digest(slot / k) != v for k, v in record["files"].items()):
        raise ValueError("incomplete committed checkpoint")
    install(run, record)


def save(path, data, *, defer=False):
    """One rename publishes the checkpoint together with the corresponding metric history."""
    import torch

    if path.name != "checkpoint.pt":
        raise ValueError("unexpected checkpoint path")
    history = data.get("history")
    if history is not None and (not history or history[-1]["step"] != data["step"]):
        raise ValueError("inconsistent checkpoint history")
    run = path.parent
    root = home(run)
    root.mkdir(exist_ok=True)
    recover(run)
    current = index(root)
    slot = root / "0" if current is None else previous(run)
    if slot.is_symlink():
        raise ValueError("invalid checkpoint slot")
    slot.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        torch.save(data, stage / path.name)
        if history is not None:
            rows = "".join(json.dumps(x, allow_nan=False) + "\n" for x in history)
            (stage / "metrics.jsonl").write_text(rows)
        files = {}
        for src in sorted(stage.iterdir()):
            files[src.name] = digest(src)
            src.replace(slot / src.name)
        record = dict(slot=slot.name, step=data["step"], generation=uuid.uuid4().hex, files=files)
        if defer:
            # Keep the last resumable update visible until we also have the inference files.
            record["fingerprint"] = data["fingerprint"]
            atomic(root / "boundary.json", record)
            return
        atomic(root / "current.json", record)
    install(run, record)


def complete(run, measurement):
    """Commit a remote segment and its measurement together after the verified export."""
    root = home(run)
    record = json.loads((root / "boundary.json").read_bytes())
    if (
        record["step"] != measurement["steps"]
        or record["fingerprint"] != measurement["fingerprint"]
    ):
        raise ValueError("measurement differs from the training boundary")
    names = (
        ("classification", "regression")
        if measurement["spec"].get("separate_tasks")
        else ("inference",)
    )
    if any(not (run / (name + ".npz")).is_file() for name in names):
        raise ValueError("incomplete boundary export")
    record["measurement"] = measurement
    atomic(root / "current.json", record)
    install(run, record)


def begin(run, step, *, resume):
    """Keep prior outputs immutable and the caller's working path stable on local resume."""
    root = home(run)
    attempts = root / "attempts"
    if attempts.is_symlink():
        raise ValueError("invalid attempt directory")
    attempts.mkdir(parents=True, exist_ok=True)
    active = root / "attempt.json"
    prior = None
    group = uuid.uuid4().hex
    fingerprint = None
    if resume:
        fingerprint = digest(run / "checkpoint.pt")
        if active.exists():
            last = json.loads(active.read_bytes())
            group = uuid.UUID(hex=last["run"]).hex
            prior = uuid.UUID(hex=last["attempt"]).hex
        else:
            prior = uuid.uuid4().hex
            (attempts / prior).mkdir()
            atomic(attempts / prior / "attempt.json", dict(run=group, attempt=prior, imported=True))
        earlier = attempts / prior
        if earlier.is_symlink() or not earlier.is_dir():
            raise ValueError("invalid parent attempt")
        target = earlier / "evidence"
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=earlier) as tmp:
                stage = Path(tmp) / "prior"
                shutil.copytree(run, stage, symlinks=True)
                stage.rename(target)
        if target.is_symlink() or digest(target / "checkpoint.pt") != fingerprint:
            raise ValueError("parent attempt changed")
    elif active.exists() or index(root):
        raise ValueError("use a fresh directory for a new run")
    identifier = uuid.uuid4().hex
    folder = attempts / identifier
    folder.mkdir()
    details = dict(
        run=group, attempt=identifier, parent=prior, start_step=step, checkpoint=fingerprint
    )
    atomic(folder / "attempt.json", details)
    atomic(active, details)
    return folder
