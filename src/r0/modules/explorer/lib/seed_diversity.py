"""Small retained seed campaigns using the explorer's actual training request path."""

import json
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.explorer.lib.saved import retain_record


def _address(value: Any) -> int:
    if type(value) is str and value.isascii() and value.isdecimal():
        value = int(value)
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError("Seed campaign addresses must be unsigned 63-bit integers")
    return value


def _structure(recipe: dict[str, Any]) -> dict[str, Any]:
    graphs: list[dict[str, Any]] = []

    def visit(node: dict[str, Any], path: str, depth: int) -> None:
        if depth > 12:
            return
        nodes = node.get("nodes")
        if (
            type(nodes) is list
            and nodes
            and all(
                type(n) is dict and "parents" in cast(dict[str, Any], n)
                for n in cast(list[Any], nodes)
            )
        ):
            parents: list[Any] = [n["parents"] for n in cast(list[Any], nodes)]
            graphs.append(
                {
                    "path": path,
                    "version": node.get("version"),
                    "nodes": len(cast(list[Any], nodes)),
                    "edges": sum(len(v) for v in parents),
                    "adjacency_signature": p.record_fingerprint(parents),
                }
            )
            return
        for key in ("base", "original", "recipe", "runtime"):
            value = node.get(key)
            if type(value) is dict:
                visit(cast(dict[str, Any], value), f"{path}.{key}", depth + 1)

    visit(recipe, "recipe", 0)
    return {
        "available": bool(graphs),
        "graphs": graphs,
        "meaning": (
            "Explicit causal parent adjacency only; excludes numeric parameters. "
            "Wrapper paths are separate, not summed."
        ),
        "reason": None
        if graphs
        else "No explicit causal parent graph found; recipe identity is not structural diversity.",
    }


def run_seed_diversity(output_dir: Path, data: dict[str, Any]) -> dict[str, Any]:
    """Generate every requested seed once, retaining outcomes without automatic filtering."""
    from r0.modules.explorer import ExplorerSession

    seeds = data.get("seeds", ["0", "1"])
    if type(seeds) is not list or not 1 <= len(cast(list[Any], seeds)) <= 4:
        raise ValueError("Seed campaign requires one to four explicit seeds")
    addresses = [_address(seed) for seed in cast(list[Any], seeds)]
    if len(set(addresses)) != len(addresses):
        raise ValueError("Seed campaign seeds must be unique")
    task_id = _address(data.get("task_id", "0"))
    raw = data["request_json"]
    if type(raw) is not str or len(raw.encode()) > 128 * 1024:
        raise ValueError("Seed campaign request must be JSON text up to 128 KiB")
    document = json.loads(raw)
    if type(document) is not dict:
        raise ValueError("Seed campaign request must be a JSON object")
    seconds = data.get("max_seconds", 10)
    byte_limit = data.get("max_bytes", 64 * 1024**2)
    if type(seconds) not in (int, float) or not 0 < seconds <= 10:
        raise ValueError("Each seed requires a guarded budget of at most 10 seconds")
    if type(byte_limit) is not int or not 1 <= byte_limit <= 64 * 1024**2:
        raise ValueError("Each seed requires at most 64 MiB archive budget")
    campaign = output_dir / "seed-campaigns" / uuid.uuid4().hex
    campaign.mkdir(parents=True)
    protocol = g.SyntheticProbeProtocol(max_rows=32, max_features=32, max_encoded_features=64)
    report: dict[str, Any] = {
        "version": "explorer-seed-diversity-v1",
        "source_request_json": raw,
        "seeds": [str(s) for s in addresses],
        "task_id": str(task_id),
        "execution_limits": {
            "max_seconds_per_seed": seconds,
            "max_bytes_per_seed": byte_limit,
            "device": "cpu",
        },
        "diagnostic_protocol": asdict(protocol),
        "meaning": (
            "A bounded addressed sample, not coverage proof. Structural adjacency, "
            "functional context probes and identities are distinct. "
            "No hard-enough threshold or training-benefit claim."
        ),
        "sampling_effect": (
            "Every requested seed is retained, including failures and "
            "constant/missing/weak extremes. No extra rejection or retries; "
            "original request policies still apply."
        ),
        "cases": [],
        "report_path": str((campaign / "report.json").relative_to(output_dir)),
    }
    retain_record(
        campaign / "request.json",
        {
            "request_json": raw,
            "seeds": report["seeds"],
            "task_id": str(task_id),
            "limits": report["execution_limits"],
        },
    )
    for index, seed in enumerate(addresses):
        directory = campaign / f"seed-{index}"
        session = ExplorerSession(directory)
        case: dict[str, Any] = {
            "seed": str(seed),
            "task_id": str(task_id),
            "status": "failed",
            "archive": None,
            "resources": None,
            "effective_request": None,
        }
        try:
            result = session.request(
                "generate_training",
                {
                    "request_json": raw,
                    "seed": seed,
                    "task_id": task_id,
                    "device": "cpu",
                    "max_seconds": seconds,
                    "max_bytes": byte_limit,
                },
            )
            task = session.task
            assert task is not None
            record = json.loads(task.recipe_json)
            context = task.inputs[task.context_indices]
            constant = 0
            for column in context.T:
                finite = column[torch.isfinite(column)]
                constant += int(finite.numel() <= 1 or bool(torch.all(finite == finite[0])))
            try:
                diagnostic = g.probe_context(task, protocol)
            except (ValueError, RuntimeError) as error:
                diagnostic = {"status": "unavailable", "reason": str(error)}
            case.update(
                status="complete",
                episode_id=task.episode_id,
                source_task_id=task.source_task_id,
                effective_request=json.loads(result["training_request_json"]),
                coverage_preview=result.get("coverage_preview"),
                archive=str((directory / result["archive"]).relative_to(output_dir)),
                resources=result["run"],
                structure=_structure(record["recipe"]),
                realized={
                    "recipe_version": record["recipe"].get("version"),
                    "family": result["view"]["family"],
                    "rows": len(task.inputs),
                    "features": task.inputs.shape[1],
                    "context_rows": len(task.context_indices),
                    "task_type": task.task_type,
                    "classes": len(task.classes),
                    "missing_cells": int(torch.isnan(task.inputs).sum()),
                    "total_cells": task.inputs.numel(),
                    "context_constant_or_empty_features": constant,
                },
                diagnostic=diagnostic,
            )
        except (ValueError, RuntimeError, OSError) as error:
            case["error"] = str(error)
        receipts = sorted(directory.glob(".attempts/*/*-result.json"))
        started = sorted(directory.glob(".attempts/*/*-started.json"))
        case["attempt_records"] = [
            str(path.relative_to(output_dir))
            for path in sorted(directory.glob(".attempts/*/*.json"))
        ]
        if case["effective_request"] is None and started:
            case["effective_request"] = json.loads(started[-1].read_text())["request"]
        if case["resources"] is None and receipts:
            case["resources"] = json.loads(receipts[-1].read_text()).get("result")
        report["cases"].append(case)
        retain_record(campaign / f"case-{index}.json", case)
    report["completed"] = sum(case["status"] == "complete" for case in report["cases"])
    report["failed"] = len(addresses) - report["completed"]
    retain_record(campaign / "report.json", report)
    exact = json.dumps(report, sort_keys=True, allow_nan=False)
    browser_report = json.loads(
        exact, parse_int=lambda value: str(value) if abs(int(value)) > 2**53 - 1 else int(value)
    )
    return {**browser_report, "report_json": exact}
