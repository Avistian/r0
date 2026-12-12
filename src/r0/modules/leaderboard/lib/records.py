"""Portable, prediction-level evidence. Never deserialize model weights."""

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from r0.modules.comparison import score

Doc = dict[str, Any]


def _hash(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _known(value: object) -> bool:
    return isinstance(value, str) and value.strip().upper() not in ("", "UNKNOWN", "PENDING")


def _validate(e: Doc) -> None:
    try:
        p, exposure = e["protocol"], e["exposure"]
        names = [
            e["run_id"],
            e["attempt_id"],
            e["environment"],
            p["split"],
            e["checkpoint"]["location"],
            e["usage"]["source"],
            *(e["generator"][key] for key in ("name", "version", "task")),
        ]
        seeds = [e["seeds"][key] for key in ("training", "task", "evaluation")]
        shapes: Doc = exposure["shapes"]
        if (
            not all(map(_known, names))
            or not re.fullmatch("[a-f0-9]{40}", e["code"])
            or e["status"] != "completed"
            or e["kind"] not in ("fixture", "experiment")
            or not isinstance(e["config"], dict)
            or not e["config"]
            or not p["version"]
            or not all(map(_known, p["query_ids"]))
            or any(type(n) is not int or n < 0 for n in seeds)
            or not shapes
            or any(type(n) is not int or n <= 0 for n in shapes.values())
            or sum(shapes.values()) != exposure["tasks"]
            or exposure["query_targets"] != len(p["query_ids"])
            or any(
                e["usage"][key] != "UNKNOWN"
                and (type(e["usage"][key]) not in (int, float) or e["usage"][key] < 0)
                for key in ("runtime_seconds", "cpu_seconds", "gpu_seconds", "storage_byte_seconds")
            )
            or (
                e["kind"] == "experiment"
                and not e["checkpoint"]["location"].startswith(
                    "https://github.com/Avistian/r0/releases/download/"
                )
            )
        ):
            raise ValueError("invalid run identity or exposure")
    except (KeyError, AttributeError, TypeError) as error:
        raise ValueError("incomplete run identity") from error


def _record(evidence: Doc, checkpoint: Path) -> Doc:
    _validate(evidence)
    if evidence["checkpoint"].get("format") == "training-v1":
        from r0.modules.training import load_checkpoint

        state = load_checkpoint(checkpoint)
        if state["config"] != evidence["config"] or state["run_id"] != evidence["run_id"]:
            raise ValueError("checkpoint provenance mismatch")
        checkpoint = checkpoint / "manifest.json"
    with checkpoint.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != evidence["checkpoint"]["sha256"]:
            raise ValueError("checkpoint mismatch")
    protocol = evidence["protocol"]
    metrics = score(
        protocol["task"],
        protocol["classes"],
        protocol["query_ids"],
        evidence["targets"],
        evidence["prediction_ids"],
        np.asarray(evidence["predictions"], dtype=np.float64),
    )
    if protocol.get("metric") not in metrics:
        raise ValueError("unknown protocol metric")
    return dict(
        version=1,
        evidence=evidence,
        protocol_sha256=_hash(protocol),
        predictions_sha256=_hash([evidence["prediction_ids"], evidence["predictions"]]),
        metrics=metrics,
    )


def save_record(path: Path, evidence: Doc, checkpoint: Path) -> str:
    """Return the SHA-256 to pin in the leaderboard and ledger."""
    record = _record(evidence, checkpoint)
    data = (json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(data)
    return hashlib.sha256(data).hexdigest()


def replay_record(path: Path, digest: str, protocol: Doc, checkpoint: Path) -> Doc:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("run record mismatch")
    record = json.loads(data)
    if _hash(protocol) != record["protocol_sha256"]:
        raise ValueError("protocol mismatch")
    expected = _record(record["evidence"], checkpoint)
    if _hash(expected) != _hash(record):
        raise ValueError("score or evidence mismatch")
    return expected["metrics"]
