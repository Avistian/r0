"""Check the shape of the paid #367 study while holding the existing ledger lock."""

import json
import sys
from decimal import Decimal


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
    return (
        set(manifest) == {"checkpoint.pt", "metrics.jsonl", "schedule.json", "audit.json"}
        and manifest["audit.json"] == entry["audit_sha256"]
        and json.loads((folder / "app.json").read_bytes())["revision"] == entry["revision"]
        and json.loads((folder / "call.json").read_bytes())["call_id"].startswith("fc-")
        and all(reference_resume.digest(base / file) == value for file, value in manifest.items())
        and json.loads((base / "metrics.jsonl").read_text())["step"] == 0
        and bool(
            reference_resume.check_state(base, json.loads((base / "audit.json").read_bytes()), 0)
        )
    )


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
        for record in reversed(earlier):
            if record.get("audit_sha256") != plan["audit_sha256"]:
                raise ValueError("already started this repeat seed")
            if any(failed_spawn(p, record) for p in out.parent.glob("no-call-*")):
                # The refusal is charged. It did not create a checkpoint or a parent.
                continue
            if not initial_restart(out.parent, record):
                raise ValueError("already started this repeat seed")
            out = out.parent
