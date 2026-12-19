"""Stage only the approved synthetic S1 payloads for a reference run."""

import hashlib
import re
from pathlib import Path

from . import modal_probe


def stage(source, root, plan, *, skip_tables=0):
    """Copy the exact synthetic subset to ephemeral disk. Check bytes before training."""
    import shutil
    from concurrent.futures import ThreadPoolExecutor

    for arm in modal_probe.ARMS:
        base = Path(arm) / "pool"
        (root / base / "ready").mkdir(parents=True)
        for file in ("published.json", "selection.jsonl", "ready/schedule.json"):
            shutil.copyfile(source / base / file, root / base / file)
    if skip_tables:
        if not 0 < skip_tables < len(plan["training"]):
            raise ValueError("invalid number of completed tables")
        # The parent checkpoint and audit already commit to the entire selection.
        records = (
            plan["training"][skip_tables:]
            + plan["validation"]
            + plan.get("balanced_validation", [])
        )
    else:
        records = plan["training"] + plan["validation"] + plan["rejected"]
    if "balanced_validation" in plan and not skip_tables:
        from . import mixture_schedule as schedules

        # Replaying selection reads the rejected candidates up to the last
        # selected task. Do not stage the transfer and test files.
        pools, _ = schedules.read_pools(root)
        for row in schedules.monitor_candidates(pools, plan):
            records.append(row)
            if row["identity"] == plan["balanced_validation"][-1]["identity"]:
                break
        else:
            raise ValueError("missing final balanced validation task")
    # A deferred spare can be trained at a later slot. Copy it once, keeping
    # the training hash, so two threads never write the same path.
    inputs = {}
    for row in records:
        key = row["arm"], row["identity"]
        if key in inputs:
            previous = inputs[key].get("sha256")
            if previous is not None and row.get("sha256", previous) != previous:
                raise ValueError("synthetic payload mismatch")
            if previous is not None:
                continue
        inputs[key] = row
    rows = list(inputs.values())

    def fetch(row):
        if row["arm"] not in modal_probe.ARMS or not re.fullmatch("[0-9a-f]{64}", row["identity"]):
            raise ValueError("invalid input record")
        path = Path(row["arm"]) / "pool/ready" / (row["identity"] + ".npz")
        raw = (source / path).read_bytes()
        if "sha256" in row and hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError("synthetic payload mismatch")
        (root / path).write_bytes(raw)

    with ThreadPoolExecutor(max_workers=16 if len(rows) >= 10000 else 8) as workers:
        for i, _ in enumerate(workers.map(fetch, rows), 1):
            if i % 100 == 0 or i == len(rows):
                print(f"stage=staging files={i}/{len(rows)}", flush=True)
