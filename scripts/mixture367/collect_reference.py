"""Collect a detached #367 call. Never create an app, a volume or a new input."""

import argparse
import importlib
import json
import re
import time
from decimal import Decimal
from pathlib import Path

from . import modal_reference, probe_provider, reference_resume


def read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing regular file {path.name}")
    return json.loads(path.read_bytes())


def reservation(run, ledger):
    record = read(run / "submission.json")
    app = read(run / "app.json")
    call_id = read(run / "call.json")["call_id"]
    key = record["evidence_key"]
    entries = [
        r for r in map(json.loads, ledger.read_text().splitlines()) if r.get("evidence_key") == key
    ]
    if (
        entries != [record]
        or not re.fullmatch(r"[a-f0-9]{32}", key)
        or not re.fullmatch(r"fc-[a-zA-Z0-9]+", call_id)
        or not re.fullmatch(r"ap-[a-zA-Z0-9]+", app["app_id"])
        or app["revision"] != record["revision"]
        or record["mode"] != "EXECUTE_REQUESTED"
        or record["app"] != "r0-367-tabicl-probe"
        or record["environment"] != "r0-367"
        or record["evidence_volume"] != "r0-367-evidence"
        or not (record["probe"] and record["diagnostic_only"])
        or not 0 < Decimal(record["modeled_usd"]) < 2
        or record["timeout"] != 2100
        or not {"segment_steps", "context_policy"}.intersection(
            modal_reference.checked_settings(record)
        )
    ):
        raise ValueError("unmatched transformer reservation")
    return record, call_id


def validate(manifest, record):
    names = {"schedule.json", "audit.json", "metrics.jsonl", "checkpoint.pt"}
    full = "measurement.json" in manifest
    if full:
        names.update({"measurement.json", "classification.npz", "regression.npz"})
    elif "pause.json" in manifest and "context_policy" in record.get("spec", {}):
        names.add("pause.json")
    if (
        set(manifest) != names
        or any(not re.fullmatch(r"[0-9a-f]{64}", v) for v in manifest.values())
        or manifest["audit.json"] != record["audit_sha256"]
        or manifest["schedule.json"] != record["schedule_sha256"]
    ):
        raise ValueError("unmatched evidence manifest")
    return full


def collect(modal, run, ledger):
    record, call_id = reservation(run, ledger)
    call = modal.FunctionCall.from_id(call_id)
    deadline = time.monotonic() + record["timeout"] + record["startup_timeout"] + 60
    manifest = probe_provider.wait_for_result(call, modal.exception.ConnectionError, deadline)
    full = validate(manifest, record)
    target = run if full else run / "interrupted"
    if target.is_symlink() or (full and (run / "interrupted").exists()):
        raise ValueError("unexpected evidence destination")
    target.mkdir(exist_ok=True)
    index = target / "manifest.json"
    if index.exists():
        if read(index) != manifest:
            raise ValueError("different saved evidence manifest")
    else:
        with index.open("x") as stream:
            json.dump(manifest, stream, sort_keys=True)
    missing = {}
    for name, expected in manifest.items():
        path = target / name
        if not path.exists() and not path.is_symlink():
            missing[name] = expected
        elif reference_resume.digest(path) != expected:
            raise ValueError(f"changed evidence file {name}")
    if missing:
        evidence = modal.Volume.from_name(
            record["evidence_volume"], environment_name=record["environment"]
        )
        probe_provider.restore(evidence, record["evidence_key"], missing, target)
    if not full:
        raise probe_provider.interruption(target)
    print(f"stage=evidence verified_files={len(manifest)} fetched={len(missing)}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--personal-workspace")
    args = parser.parse_args(argv)
    if args.personal_workspace:
        modal_reference.personal_account(args.personal_workspace)
    elif probe_provider.service_user() != "r0-367-run":
        raise ValueError("expected the r0-367-run service user")
    collect(importlib.import_module("modal"), args.run, args.ledger)


if __name__ == "__main__":
    main()
