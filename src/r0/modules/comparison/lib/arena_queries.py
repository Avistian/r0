"""Private, explicitly requested query evidence for local paired audits."""

import hashlib
import json
import os
from pathlib import Path
from typing import cast

import numpy as np

from .arena import DESCRIPTORS
from .arena_scores import arena_summary, top_label_ece
from .scoring import score
from .storage import Document, digest, encoded

VERSION = "tabarena-367-queries-v1"
IDENTITY = ("training_seed", "step", "run_id", "checkpoint_sha256", "weights_sha256", "arm")


def write_arena_queries(path: Path, result: Document, records: list[Document]) -> Document:
    """Bind the unextended score document to a separate private, exclusive file."""
    fields = {
        "did",
        "task",
        "source_sha256",
        "split_sha256",
        "classes",
        "query_ids",
        "targets",
        "r0",
        "simple",
        "boosted_tree",
    }
    if any(record.keys() != fields for record in records):
        raise ValueError("unexpected private evidence fields")
    payload = dict(
        version=VERSION,
        **{key: result[key] for key in IDENTITY},
        result_sha256=digest(result),
        datasets=records,
    )
    raw = encoded(payload) + b"\n"
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as stream:
        stream.write(raw)
    return dict(
        version=VERSION,
        sha256=hashlib.sha256(raw).hexdigest(),
        queries=sum(len(r["query_ids"]) for r in records),
    )


def _read(path: Path, pin: str) -> Document:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("evidence digest mismatch")
    return cast(Document, json.loads(raw))


def _verify_row(row: Document, data: Document, target: str) -> None:
    if any(row[key] != data[key] for key in ("did", "task", "source_sha256", "split_sha256")):
        raise ValueError("dataset or split mismatch")
    n = row["rows"]
    count = 4096 if n >= 4096 else min(n, 2560)
    context = 3072 if count == 4096 else count * 3 // 5
    indices = np.random.default_rng(367).permutation(n)[:count].tolist()
    split = digest(dict(source=row["source_sha256"], context=context, rows=indices, target=target))
    ids, classes, targets = data["query_ids"], data["classes"], data["targets"]
    if (
        split != row["split_sha256"]
        or context != row["context"]
        or len(ids) != row["queries"]
        or ids != [str(i) for i in indices[context:]]
        or len(classes) != row["classes"]
    ):
        raise ValueError("query split changed")
    for predictor in ("simple", "boosted_tree", "r0"):
        values = np.asarray(data[predictor], dtype=np.float64)
        scores = score(row["task"], classes, ids, targets, ids, values)
        if scores[row["metric"]] != row[predictor]:
            raise ValueError("score disagrees with local predictions")
        if predictor == "r0":
            ece = top_label_ece(classes, targets, values) if classes else None
            if (
                ece != row["ece"]
                or scores.get("mae") != row["mae"]
                or scores.get("accuracy") != row["accuracy"]
            ):
                raise ValueError("companion score mismatch")


def _replay(entry: tuple[Path, str, Path]) -> tuple[Document, list[Document]]:
    path, pin, sidecar = entry
    report = _read(path, pin)
    binding = report.pop("query_evidence")
    evidence = _read(sidecar, binding["sha256"])
    if (
        binding["version"] != VERSION
        or evidence["version"] != VERSION
        or evidence["result_sha256"] != digest(report)
        or any(evidence[k] != report[k] for k in IDENTITY)
        or report["seed"] != 367
        or report["version"] != "tabarena-v0.1-dev-367-v1"
    ):
        raise ValueError("result identity mismatch")
    rows: list[Document] = report["datasets"]
    details: list[Document] = evidence["datasets"]
    if (
        not rows
        or len(rows) != len(details)
        or binding["queries"] != sum(r["queries"] for r in rows)
    ):
        raise ValueError("missing query evidence")
    for row, data in zip(rows, details, strict=True):
        _verify_row(row, data, report["target"])
    replay = arena_summary(rows)
    if report["status"] == "INCOMPLETE":
        replay["primary"] = None
    elif (
        report["status"] != "SCORED"
        or report["descriptors_sha256"] != DESCRIPTORS
        or len({row["did"] for row in rows}) != 48
        or len(rows) != 48
        or report["refusals"]
        or replay["primary"] is None
    ):
        raise ValueError("invalid scored panel")
    if any(replay[key] != report[key] for key in replay):
        raise ValueError("summary score mismatch")
    return report, details


def audit_arena_pair(
    reference: tuple[Path, str, Path], candidate: tuple[Path, str, Path]
) -> Document:
    """Verify paired score pins and emit only dataset-level changes, candidate minus reference."""
    left, base = _replay(reference)
    right, other = _replay(candidate)
    if any(
        left.get(k) != right.get(k)
        for k in (
            "training_seed",
            "step",
            "target",
            "device",
            "model",
            "training_config",
            "tasks",
            "descriptors_sha256",
            "status",
        )
    ):
        raise ValueError("unmatched evaluation settings")
    matched = 0
    changes: list[Document] = []
    for a, b, x, y in zip(left["datasets"], right["datasets"], base, other, strict=True):
        if any(
            x[k] != y[k]
            for k in (
                "did",
                "source_sha256",
                "split_sha256",
                "query_ids",
                "classes",
                "targets",
                "simple",
                "boosted_tree",
            )
        ):
            raise ValueError("paired query or baseline mismatch")
        matched += a["queries"]
        changes.append(
            dict(
                did=a["did"],
                metric=a["metric"],
                loss_delta=b["r0"] - a["r0"],
                skill_delta=None if a["skill"] is None else b["skill"] - a["skill"],
                mae_delta=None if a["mae"] is None else b["mae"] - a["mae"],
                ece_delta=None if a["ece"] is None else b["ece"] - a["ece"],
            )
        )
    return dict(
        status=left["status"],
        reference_sha256=reference[1],
        candidate_sha256=candidate[1],
        training_seed=left["training_seed"],
        step=left["step"],
        matched_queries=matched,
        primary_delta=None if left["primary"] is None else right["primary"] - left["primary"],
        datasets=changes,
    )
