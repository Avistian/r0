"""Check the shape of the paid #367 study while holding the existing ledger lock."""

import json
from decimal import Decimal


def failed_spawn(folder, entry):
    """Only the known provider refusal before issuing a call can release a parent."""
    if (
        (folder / "call.json").exists()
        or folder.is_symlink()
        or any(
            (folder / f).is_symlink()
            for f in ("app.json", "submit.log", "call.json", "submission.json")
        )
    ):
        return False
    try:
        log = (folder / "submit.log").read_text()
        app = json.loads((folder / "app.json").read_bytes())
        saved = json.loads((folder / "submission.json").read_bytes())
    except (OSError, ValueError):
        return False
    return (
        saved == entry
        and isinstance(app, dict)
        and app.get("revision") == entry["revision"]
        and isinstance(app.get("app_id"), str)
        and app["app_id"].startswith("ap-")
        and app["app_id"] in log
        and "stage=result waiting" not in log
        and "call = run.spawn(" in log
        and "ConflictError: The app is stopped or disabled" in log
    )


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
