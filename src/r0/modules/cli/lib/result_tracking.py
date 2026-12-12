"""One private offline W&B summary per reconciled result."""

import csv
import hashlib
import importlib
import json
import re
from pathlib import Path
from typing import Any


def buffer_result(path: Path, spool: Path, *, entity: str, deliver: bool = True) -> dict[str, Any]:
    """Claim the attempt before invoking the offline SDK. Keep ambiguous claims."""
    data = path.read_bytes()
    record = json.loads(data)
    e = record["evidence"]
    attempt = e["attempt_id"]
    if not all(
        re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", key) for key in (entity, attempt, e["run_id"])
    ):
        raise ValueError("invalid W&B identity")
    pin = hashlib.sha256(data).hexdigest()
    relative = f"results/runs/{path.name}"
    links: dict[str, object] = {"record": relative, "record_sha256": pin}
    for index in ("budget-ledger", "leaderboard"):
        if index == "leaderboard" and e["status"] != "completed":
            continue
        with (path.parent.parent / f"{index}.csv").open(newline="") as stream:
            rows = [row for row in csv.DictReader(stream) if row["attempt_id"] == attempt]
        if (
            len(rows) != 1
            or rows[0]["record_sha256"] != pin
            or rows[0]["record"] != relative
            or rows[0]["run_id"] != e["run_id"]
        ):
            raise ValueError(f"{index} link mismatch")
        links[index] = f"results/{index}.csv"
    config = {
        key: e[key]
        for key in (
            "run_id",
            "attempt_id",
            "kind",
            "status",
            "code",
            "config",
            "generator",
            "seeds",
        )
    }
    if e["status"] == "completed":
        checkpoint = e["checkpoint"]
        if e["kind"] == "experiment" and not checkpoint["location"].startswith(
            "https://github.com/Avistian/r0/releases/download/"
        ):
            raise ValueError("release reference missing")
        if not re.fullmatch("[a-f0-9]{64}", checkpoint["sha256"]):
            raise ValueError("checkpoint digest missing")
        config.update(checkpoint=checkpoint, predictions_sha256=record["predictions_sha256"])
    config.update(
        links,
        protocol_sha256=record["protocol_sha256"],
        training_attempt=e.get("training_attempt", attempt),
    )
    receipt: dict[str, Any] = dict(
        id=f"result-{attempt}",
        group=e["run_id"],
        entity=entity,
        project="r0",
        config=config,
        metrics=record.get("metrics", {}),
    )
    directory = spool / receipt["id"]
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "summary.json").write_text(
        json.dumps(receipt, sort_keys=True, allow_nan=False, indent=2)
    )
    if deliver:
        try:
            sdk = importlib.import_module("wandb")
            run = sdk.init(
                project="r0",
                entity=entity,
                id=receipt["id"],
                group=e["run_id"],
                config=config,
                mode="offline",
                dir=str(directory),
                resume="never",
                settings=sdk.Settings(
                    init_timeout=10,
                    disable_git=True,
                    save_code=False,
                    console="off",
                    x_disable_stats=True,
                ),
            )
            run.summary.update(receipt["metrics"])
            run.finish()
        except Exception as error:
            (directory / "failure.json").write_text(json.dumps({"error": type(error).__name__}))
            raise
        (directory / "buffered").touch(exist_ok=False)
    return receipt
