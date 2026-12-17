"""Resume a bounded synthetic probe only from a charged, verified training checkpoint."""

import hashlib
import json
import re
import shutil
from decimal import Decimal
from pathlib import Path


def digest(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"invalid checkpoint artifact: {path.name}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def retained(folder, raw):
    """A provider restart can return evidence, never repeat the charged training."""
    if not (folder / "audit.json").is_file() or (folder / "audit.json").read_bytes() != raw:
        raise ValueError("the existing evidence does not match the audit")
    names = {"audit.json", "metrics.jsonl", "schedule.json", "checkpoint.pt"}
    if not all((folder / name).is_file() for name in names):
        raise ValueError("preempted before a complete checkpoint was saved")
    if (folder / "measurement.json").is_file():
        names.add("measurement.json")
        names.update(path.name for path in folder.glob("*.npz"))
    names.update(path.relative_to(folder).as_posix() for path in folder.glob("step-*/*.npz"))
    print("stage=evidence returning retained files without rerunning training", flush=True)
    return {name: digest(folder / name) for name in sorted(names)}


def required(spec, step):
    if type(step) is not int or not 0 < step < spec["steps"]:
        raise ValueError("the checkpoint must be strictly inside the run")
    names = {"schedule.json", "metrics.jsonl", "checkpoint.pt"}
    snapshot = spec.get("snapshot_step")
    if snapshot and step >= snapshot:
        names.update(f"step-{snapshot}/{name}.npz" for name in ("classification", "regression"))
    return names


def check_state(folder, audit, step):
    import torch

    from . import mixture_schedule as schedules
    from . import tabicl_optimization, tabicl_specialists, tabicl_train

    spec = audit["spec"]
    plan = audit["schedule"]
    history = list(map(json.loads, (folder / "metrics.jsonl").read_text().splitlines()))
    state = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)
    expected = dict(
        spec=spec,
        publication=plan["publications"],
        train_order=tabicl_train.training_order(plan["training"]),
        validation=[r["identity"] for r in plan["validation"]],
        schedule_sha256=schedules.digest(plan),
    )
    if (
        expected["schedule_sha256"] != audit["schedule_sha256"]
        or json.loads((folder / "schedule.json").read_bytes()) != plan
        or state["plan"] != expected
        or state["step"] != step
        or state["history"] != history
        or history[0]["step"] != 0
        or history[-1]["step"] != step
        or history[-1]["tables"] != step * spec["batch"]
        or len(plan["training"]) != spec["steps"] * spec["batch"]
    ):
        raise ValueError("different checkpoint history or training schedule")
    net = tabicl_train.build(spec, "cpu")
    net.load_state_dict(state["model"])
    if tabicl_train.model.weight_fingerprint(net) != state["fingerprint"]:
        raise ValueError("different parent weights")
    tabicl_optimization.build(net, spec).load_state_dict(state["optimizer"])
    snapshot = spec.get("snapshot_step")
    if snapshot and step >= snapshot:
        [event] = [row for row in history if row["step"] == snapshot]
        earlier = tabicl_specialists.load(folder / f"step-{snapshot}", spec)
        if tabicl_train.model.weight_fingerprint(earlier) != event["snapshot_fingerprint"]:
            raise ValueError("different parent snapshot")
    return state["fingerprint"]


def prepare(parent, ledger, spec):
    """Reuse the exact preflight already validated by the first GPU, including the split."""
    submission = json.loads((parent / "submission.json").read_bytes())
    app = json.loads((parent / "app.json").read_bytes())
    key = submission["evidence_key"]
    if (
        submission not in [json.loads(line) for line in ledger.read_text().splitlines()]
        or submission["app"] != "r0-367-tabicl-probe"
        or submission["environment"] != "r0-367"
        or submission["evidence_volume"] != "r0-367-evidence"
        or not re.fullmatch("[0-9a-f]{32}", key)
        or submission["mode"] != "EXECUTE_REQUESTED"
        or app["revision"] != submission["revision"]
        or not (submission["probe"] and submission["diagnostic_only"])
        or not 0 < Decimal(submission["modeled_usd"]) < 2
        or (parent / "measurement.json").exists()
    ):
        raise ValueError("expected an interrupted transformer reservation in the shared ledger")
    folder = parent / "interrupted"
    manifest = json.loads((folder / "manifest.json").read_bytes())
    raw = (folder / "audit.json").read_bytes()
    if submission["audit_sha256"] != hashlib.sha256(raw).hexdigest():
        raise ValueError("parent audit digest mismatch")
    audit = json.loads(raw)
    if (
        spec != submission["spec"]
        or spec != audit["spec"]
        or submission["schedule_sha256"] != audit["schedule_sha256"]
    ):
        raise ValueError("different probe or training schedule")
    for name in ("audit.json", "metrics.jsonl", "schedule.json", "checkpoint.pt"):
        if digest(folder / name) != manifest.get(name):
            raise ValueError("parent evidence digest mismatch")
    step = json.loads((folder / "metrics.jsonl").read_text().splitlines()[-1])["step"]
    files = required(spec, step)
    if set(manifest) != files | {"audit.json"}:
        raise ValueError("incomplete or unexpected parent files")
    for name in files:
        if name.startswith("step-") and digest(folder / name) != manifest[name]:
            raise ValueError("parent snapshot digest mismatch")
    fingerprint = check_state(folder, audit, step)
    audit["continuation"] = dict(
        evidence_key=key,
        revision=app["revision"],
        audit_sha256=submission["audit_sha256"],
        step=step,
        fingerprint=fingerprint,
        files={name: manifest[name] for name in sorted(files)},
    )
    return audit


def restore(root: Path, out: Path, audit):
    """Copy the exact saved state into a fresh directory, without modifying its source."""
    info = audit["continuation"]
    step = info["step"]
    key = info["evidence_key"]
    files = info["files"]
    if not re.fullmatch("[0-9a-f]{32}", key) or set(files) != required(audit["spec"], step):
        raise ValueError("unsafe or unexpected checkpoint paths")
    folder = root / key
    if digest(folder / "audit.json") != info["audit_sha256"]:
        raise ValueError("remote parent audit digest mismatch")
    out.mkdir()
    for name, expected in files.items():
        src = folder / name
        dest = out / name
        if not src.resolve().is_relative_to(root.resolve()) or src.is_symlink():
            raise ValueError("unsafe checkpoint paths")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        if digest(dest) != expected:
            raise ValueError("remote checkpoint digest mismatch")
    if check_state(out, audit, step) != info["fingerprint"]:
        raise ValueError("parent checkpoint changed")
    print(f"stage=resume step={step} verified_files={len(files)}", flush=True)
    return step
