"""Check the shape of the paid #367 study while holding the existing ledger lock."""

import hashlib
import json
import stat
import sys
from decimal import Decimal

# The very first context image failed before app.run entered the submission block.
# Pin all three original receipts. A similar traceback from any other run is insufficient.
BUILD_REFUSAL = {
    "submission.json": "290de689989b82d4803816055f0323a69e739379e21fa6759d5118364b8dfd7e",
    "submit.log": "2ad6e21079cc7628f62af81a190069f7af48c2fcf3a3529b88667726c515899c",
    "provider.json": "11d1a7f2db52d2a23342a6b6134f5a79e26e80115850d26b6eb769467a2ddb83",
}


def context_build_failed(folder, entry):
    """Prove that the initial worker revision never ran. Preserve its full charge."""
    if not entry.get("context_parent") or entry.get("linked_readonly_archive") is not True:
        return False
    try:
        if folder.is_symlink() or {p.name for p in folder.iterdir()} != set(BUILD_REFUSAL):
            return False
        data = {}
        for name, digest in BUILD_REFUSAL.items():
            path = folder / name
            if path.is_symlink() or not path.is_file():
                return False
            data[name] = path.read_bytes()
            if hashlib.sha256(data[name]).hexdigest() != digest:
                return False
        (status,) = json.loads(data["provider.json"])
        log = data["submit.log"].decode()
        return (
            json.loads(data["submission.json"]) == entry
            and status["description"] == entry["app"]
            and status["state"] == "stopped"
            and status["tasks"] == "0"
            and f"/{entry['environment']}/{status['app_id']}" in log
            and "with modal.enable_output(), app.run(" in log
            and "in __aenter__" in log
            and "modal.exception.ExecutionError:" in log
            and "source.tar was modified during build process." in log
            and "run.spawn(" not in log
            and "stage=result waiting" not in log
        )
    except (OSError, KeyError, TypeError, ValueError):
        return False


def unique_build_refusal(root, entry):
    """Reject duplicate or ambiguous first-attempt receipts anywhere among the siblings."""
    try:
        matched = []
        # A glob can silently skip inaccessible directories. Only a missing receipt is OK.
        for sibling in root.iterdir():
            mode = sibling.lstat().st_mode
            if stat.S_ISLNK(mode):
                return False
            if not stat.S_ISDIR(mode):
                continue
            path = sibling / "submission.json"
            try:
                receipt = path.lstat()
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(receipt.st_mode):
                return False
            saved = json.loads(path.read_bytes())
            if not isinstance(saved, dict):
                return False
            if saved.get("evidence_key") == entry["evidence_key"]:
                matched.append(path.parent)
        return (
            len(matched) == 1
            and matched[0].name.startswith("no-call-")
            and context_build_failed(matched[0], entry)
        )
    except (OSError, KeyError, ValueError):
        return False


def lease_refusal(entry, app_id):
    return dict(
        app_id=app_id,
        evidence_key=entry["evidence_key"],
        revision=entry["revision"],
        audit_sha256=entry["audit_sha256"],
        archive_sha256=entry["typed_archive_sha256"],
    )


def record_lease_refusal(out, entry, app_id):
    """Only called on a failed local check immediately before spawn."""
    data = json.dumps(lease_refusal(entry, app_id), sort_keys=True)
    with (out / "lease-refused.json").open("x") as f:
        f.write(data)
    print(f"stage=upload lease_refused {data}", file=sys.stderr, flush=True)


def failed_spawn(folder, entry):
    """Require positive evidence of a provider refusal or a failed pre-spawn lease."""
    if (
        (folder / "call.json").exists()
        or folder.is_symlink()
        or any(
            (folder / f).is_symlink()
            for f in (
                "app.json",
                "submit.log",
                "call.json",
                "submission.json",
                "lease-refused.json",
            )
        )
    ):
        return False
    try:
        log = (folder / "submit.log").read_text()
        app = json.loads((folder / "app.json").read_bytes())
        saved = json.loads((folder / "submission.json").read_bytes())
    except (OSError, ValueError):
        return False
    if not (
        saved == entry
        and isinstance(app, dict)
        and app.get("revision") == entry["revision"]
        and isinstance(app.get("app_id"), str)
        and app["app_id"].startswith("ap-")
        and app["app_id"] in log
        and "stage=result waiting" not in log
    ):
        return False
    marker = folder / "lease-refused.json"
    if not marker.exists():
        return "call = run.spawn(" in log and "ConflictError: The app is stopped or disabled" in log
    if entry.get("linked_readonly_archive") is not True or "call = run.spawn(" in log:
        return False
    try:
        expected = json.dumps(lease_refusal(entry, app["app_id"]), sort_keys=True)
        return (
            marker.read_text() == expected
            and f"stage=upload lease_refused {expected}" in log.splitlines()
        )
    except (OSError, KeyError, ValueError):
        return False


def initial_restart(folder, entry):
    """An interrupted first attempt may have returned only a verified step zero."""
    from . import reference_resume

    submission = folder / "submission.json"
    if not submission.is_file() or json.loads(submission.read_bytes()) != entry:
        return False
    base = folder / "interrupted"
    if not (base / "manifest.json").is_file() or (folder / "measurement.json").exists():
        return False
    manifest = json.loads((base / "manifest.json").read_bytes())
    if not (
        set(manifest) == {"checkpoint.pt", "metrics.jsonl", "schedule.json", "audit.json"}
        and manifest["audit.json"] == entry["audit_sha256"]
        and json.loads((folder / "app.json").read_bytes())["revision"] == entry["revision"]
        and json.loads((folder / "call.json").read_bytes())["call_id"].startswith("fc-")
        and all(reference_resume.digest(base / file) == value for file, value in manifest.items())
        and json.loads((base / "metrics.jsonl").read_text())["step"] == 0
    ):
        return False
    audit = json.loads((base / "audit.json").read_bytes())
    if "continuation" in audit or audit["spec"] != entry["spec"]:
        return False
    actual = reference_resume.check_state(base, audit, 0)
    if "context_policy" in entry["spec"]:
        return actual == entry["spec"]["initial_fingerprint"]
    return bool(actual)


def check(out, plan, entries, before, limit):
    parent = plan.get("continuation", {}).get("evidence_key")
    if parent:
        for record in entries:
            if record.get("continuation", {}).get("evidence_key") != parent:
                continue
            if record.get("audit_sha256") != plan["audit_sha256"] or not any(
                failed_spawn(p, record) for p in out.parent.glob("no-call-*")
            ):
                raise ValueError("this parent already has a paid continuation")
    if (
        "context_parent" in plan
        or "context_policy" in plan.get("spec", {})
        or "training_bank" in plan
    ):
        context_study(out, plan, entries, before, limit, parent)
        return
    if not plan.get("context_repeat"):
        return
    same = [r for r in entries if r.get("context_repeat")]
    if not same:
        # The longest comparable mixed run required five reservations.
        # Leave room for both seeds before starting. Only one call is charged here.
        if before + 10 * Decimal(plan["modeled_usd"]) > limit:
            raise ValueError("insufficient reservation room for a repeat pair")
        return
    if any(
        r["spec"]["graph_index"] != plan["spec"]["graph_index"] or r["revision"] != plan["revision"]
        for r in same
    ):
        raise ValueError("different repeat policy or revision")
    if not parent:
        earlier = [r for r in same if r["seed"] == plan["seed"]]
        check_start(out, plan, earlier)


def context_study(out, plan, entries, before, limit, parent):
    """Match the completed draw without treating these new schedules as repeat retries."""
    from . import context_probe, context_training, replacement

    spec = plan["spec"]
    fresh = replacement.tagged(plan)
    name, pin, audits, conditions = context_training.binding(spec)
    source = plan.get("context_parent", {})
    original = [r for r in entries if r.get("evidence_key") == source.get("evidence_key")]
    if (
        len(original) != 1
        or source != context_probe.parent_reference(spec, original[0])
        or plan["seed"] != spec["seed"]
        or plan["schedule_sha256"] != pin[spec["context_policy"]]
        or plan.get("context_repeat")
    ):
        raise ValueError("unmatched context parent or schedule")
    prior = [r for r in entries if replacement.tagged(r) == fresh and r.get("context_parent")]
    checks = plan.get("context_checks", {})
    if (
        set(checks) != set(conditions)
        or checks != audits
        or (not parent and checks[name] != plan["audit_sha256"])
        or any(r["context_checks"] != checks for r in prior)
    ):
        raise ValueError("all four matching context dry runs are required")
    # Only the first reservation can predate the study's common worker revision.
    # Recheck the proof even for nested continuations. The ledger total is unchanged.
    root = out
    while root.name == "continuation":
        root = root.parent
    if fresh:
        replacement.check_parents(entries)
        replacement.admit(plan, prior, before, limit)
    else:
        if prior and unique_build_refusal(root.parent, prior[0]):
            prior = prior[1:]
        if not prior and before + 10 * Decimal(plan["modeled_usd"]) > limit:
            raise ValueError("insufficient reservation room for both context pairs")
    if any(r["revision"] != plan["revision"] for r in prior):
        raise ValueError("different revision within the context study")
    same = [
        r
        for r in prior
        if r["seed"] == plan["seed"] and r["spec"]["context_policy"] == spec["context_policy"]
    ]
    if any(r["context_parent"] != source or r["spec"] != spec for r in same):
        raise ValueError("changed context parent or training configuration")
    if parent:
        if sum(r.get("evidence_key") == parent for r in same) != 1:
            raise ValueError("different context continuation")
        return
    check_start(out, plan, same)


def check_start(out, plan, earlier):
    """A refused spawn or an interrupted initial checkpoint still consumes its reservation."""
    for record in reversed(earlier):
        if record.get("audit_sha256") != plan["audit_sha256"]:
            raise ValueError("already started this repeat seed")
        if any(failed_spawn(p, record) for p in out.parent.glob("no-call-*")):
            continue
        if not initial_restart(out.parent, record):
            raise ValueError("already started this repeat seed")
        out = out.parent
