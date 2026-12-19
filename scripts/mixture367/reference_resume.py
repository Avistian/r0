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
    elif (folder / "pause.json").is_file() and "context_policy" in json.loads(raw)["spec"]:
        names.add("pause.json")
    if any(folder.glob("step-*/*.npz")):
        snapshot = json.loads(raw)["spec"].get("snapshot_step")
        step = json.loads((folder / "metrics.jsonl").read_text().splitlines()[-1])["step"]
        if snapshot and step >= snapshot:
            names.update(f"step-{snapshot}/{key}.npz" for key in ("classification", "regression"))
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


def restore_optimizer(optimizer, state, step):
    if step == 0 and (
        state.get("extensions") != [] or state["optimizer"] != optimizer.state_dict()
    ):
        raise ValueError("the initial checkpoint has an extension or a changed optimizer")
    optimizer.load_state_dict(state["optimizer"])


def check_context_history(audit, history, fingerprint):
    """Verify every preceding interval including the exact history copied from the parent."""
    spec = audit["spec"]
    stop = history[-1]["step"]
    interval = spec["interval"]
    initial = spec["initial_fingerprint"]
    if history[0].get("initial_fingerprint") != initial or (stop == 0 and fingerprint != initial):
        raise ValueError("different initial context weights")
    if "training_bank" in spec:
        from . import replacement

        replacement.check_initial(spec["seed"], history[0])
    if (
        type(stop) is not int
        or not 0 <= stop <= spec["steps"]
        or [row["step"] for row in history] != list(range(0, stop + 1, interval))
    ):
        raise ValueError("different context checkpoint intervals")
    if "continuation" in audit:
        prior = audit["continuation"]
        step = prior["step"]
        if type(step) is not int or not 0 < step <= stop or step % interval:
            raise ValueError("invalid context checkpoint progress")
        previous = history[: step // interval + 1]
        raw = "".join(json.dumps(row, allow_nan=False) + "\n" for row in previous).encode()
        if hashlib.sha256(raw).hexdigest() != prior["files"]["metrics.jsonl"]:
            raise ValueError("changed context history before resume")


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
    if "context_policy" in spec:
        check_context_history(audit, history, state["fingerprint"])
    restore_optimizer(tabicl_optimization.build(net, spec), state, step)
    snapshot = spec.get("snapshot_step")
    if snapshot and step >= snapshot:
        [event] = [row for row in history if row["step"] == snapshot]
        earlier = tabicl_specialists.load(folder / f"step-{snapshot}", spec)
        if tabicl_train.model.weight_fingerprint(earlier) != event["snapshot_fingerprint"]:
            raise ValueError("different parent snapshot")
    return state["fingerprint"]


def segment(spec, start):
    """Reserve only through the next boundary of a single continuous training schedule."""
    total = spec["steps"]
    length = spec["segment_steps"]
    if (
        type(start) is not int
        or not 0 <= start < total
        or type(length) is not int
        or not 0 < length < total
        or total % length
    ):
        raise ValueError("invalid training segment")
    return dict(start_step=start, end_step=(start // length + 1) * length, total_steps=total)


def check_progress(spec, span, step, planned):
    """Only a measured boundary may advance to the next paid segment."""
    if (
        not span
        or span != segment(spec, span["start_step"])
        or not span["start_step"] < step <= span["end_step"]
        or planned != (step == span["end_step"])
    ):
        raise ValueError("invalid segment progress or missing inference export at boundary")


def verify_segment(folder, spec, step, fingerprint, schedule_sha256):
    """A planned stop has a complete inference export, but more training is due."""
    data = json.loads((folder / "measurement.json").read_bytes())
    span = segment(spec, data["start_step"])
    if (
        span["end_step"] != step
        or step >= spec["steps"]
        or data["status"] != "SEGMENT_COMPLETE"
        or not data["diagnostic_only"]
        or data["steps"] != step
        or data["spec"] != spec
        or data["fingerprint"] != fingerprint
        or data["schedule_sha256"] != schedule_sha256
        or data["tables"] != step * spec["batch"]
        or data["query_targets"] != data["tables"] * spec["queries"]
        or data["measured_tables"] != (step - span["start_step"]) * spec["batch"]
    ):
        raise ValueError("invalid completed training segment")
    return span


def check_pause(folder, manifest, start, step):
    """Keep pause accounting with this attempt. It is never a new optimizer input."""
    path = folder / "pause.json"
    if "pause.json" not in manifest and not path.exists():
        return set()
    if digest(path) != manifest.get("pause.json"):
        raise ValueError("different context pause receipt")
    timing = json.loads(path.read_bytes())
    if (
        timing.get("start_step") != start
        or timing.get("stop_step") != step
        or not start < step
        or any(
            type(timing.get(key)) not in (int, float) or not 0 <= timing[key] < float("inf")
            for key in ("seconds", "staging_seconds", "peak_gib")
        )
    ):
        raise ValueError("invalid context pause measurement")
    return {"pause.json"}


def prepare(parent, ledger, spec):
    """Reuse the exact preflight already validated by the first GPU, including the split."""
    submission = json.loads((parent / "submission.json").read_bytes())
    app = json.loads((parent / "app.json").read_bytes())
    key = submission["evidence_key"]
    planned = (parent / "measurement.json").exists()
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
        or (planned and ("segment_steps" not in spec or (parent / "interrupted").exists()))
    ):
        raise ValueError("expected an interrupted transformer reservation in the shared ledger")
    folder = parent if planned else parent / "interrupted"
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
    retained_only = False
    receipts = set()
    if "segment_steps" in spec:
        expected = segment(spec, audit.get("continuation", {}).get("step", 0))
        if submission.get("segment") != expected:
            raise ValueError("segment does not match the reserved interval")
        # A preemption before the first new checkpoint is safe only when the
        # returned artifacts still match the exact parent named by this audit.
        retained_only = not planned and step == expected["start_step"] > 0
        if not retained_only:
            check_progress(spec, expected, step, planned)
    elif "context_policy" in spec:
        start = audit.get("continuation", {}).get("step", 0)
        if (
            type(start) is not int
            or type(step) is not int
            or not 0 <= start <= step < spec["steps"]
            or not step
            or start % spec["interval"]
            or step % spec["interval"]
            or submission.get("continuation") != audit.get("continuation")
        ):
            raise ValueError("invalid context checkpoint progress")
        retained_only = step == start
        receipts = check_pause(folder, manifest, start, step)
    files = required(spec, step)
    exports = {"measurement.json", "classification.npz", "regression.npz"} if planned else set()
    if set(manifest) != files | {"audit.json"} | exports | receipts:
        raise ValueError("incomplete or unexpected parent files")
    for name in files | exports:
        if (name in exports or name.startswith("step-")) and digest(folder / name) != manifest[
            name
        ]:
            raise ValueError("parent snapshot digest mismatch")
    fingerprint = check_state(folder, audit, step)
    if retained_only:
        prior = audit["continuation"]
        if (
            submission.get("continuation") != prior
            or prior["evidence_key"] == key
            or prior["revision"] != app["revision"]
            or not json.loads((parent / "call.json").read_bytes())["call_id"].startswith("fc-")
            or prior["fingerprint"] != fingerprint
            or prior["files"] != {name: manifest[name] for name in files}
        ):
            raise ValueError("retained checkpoint differs from its parent")
    if planned:
        span = verify_segment(folder, spec, step, fingerprint, audit["schedule_sha256"])
        if span != submission.get("segment") or span["start_step"] != audit.get(
            "continuation", {}
        ).get("step", 0):
            raise ValueError("segment does not match the reserved interval")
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
