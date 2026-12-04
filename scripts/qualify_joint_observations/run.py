"""Bounded selected-extreme observations, real archives, delivery and exclusive phase clocks."""

import argparse
import hashlib
import json
import platform
import subprocess
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from cases import cases

from r0.modules import generation as g
from r0.modules import priors as p

ROOT = Path(__file__).resolve().parents[2]


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def timed(phases, name, call):
    started = time.perf_counter()
    try:
        return call()
    finally:
        phases[name] = time.perf_counter() - started


def equal(a, b):
    for name in (
        "inputs",
        "targets",
        "scores",
        "probabilities",
        "context_indices",
        "query_indices",
        "missing_mask",
    ):
        x, y = getattr(a, name), getattr(b, name)
        if x is None or y is None:
            assert x is y, name
        else:
            torch.testing.assert_close(x, y, rtol=0, atol=0, equal_nan=True)
    for name in (
        "recipe_json",
        "mechanism_json",
        "feature_schema",
        "classes",
        "source_task_id",
        "episode_id",
    ):
        assert getattr(a, name) == getattr(b, name), name


def one_online(request):
    with g.OnlineDatasetStream(request, workers=1) as stream:
        item = next(stream)
        task = item.task
        stream.acknowledge(item.task_id, used_for_training=False)
        state = stream.state_dict()
        assert next(stream, None) is None
    with g.OnlineDatasetStream(
        request, workers=1, state=g.OnlineStreamState.from_dict(state)
    ) as resumed:
        assert next(resumed, None) is None
    return task, state


def metrics(task):
    x, y = task.inputs.numpy(), task.targets.numpy()
    kinds = [f.kind for f in task.feature_schema]
    result = {
        "rows": len(x),
        "features": x.shape[1],
        "context_rows": len(task.context_indices),
        "query_rows": len(task.query_indices),
        "feature_kinds": kinds,
        "missing_cells": int(np.isnan(x).sum()),
        "cells": x.size,
        "target_std": float(np.std(y)),
        "classes": list(task.classes),
    }
    result["class_counts"] = {
        str(i): int(np.count_nonzero(y == i)) for i in range(len(task.classes))
    }
    result["observed_category_counts"] = {
        str(i): {
            str(v): int(np.count_nonzero(x[:, i] == v))
            for v in np.unique(x[np.isfinite(x[:, i]), i])
        }
        for i, kind in enumerate(kinds)
        if kind != "continuous"
    }
    result["context_missing_cells"] = int(np.isnan(x[task.context_indices.numpy()]).sum())
    return result


def oracle(profile, clean, observed):
    if profile in ("identity", "affine"):
        expected = clean.inputs.clone()
        if profile == "affine":
            expected[:, 0] = -2 * expected[:, 0] + 3
        torch.testing.assert_close(observed.inputs, expected, rtol=0, atol=0)
        return {"scope": "literal elementwise equation", "status": "PASS"}
    if profile == "constant-target":
        assert torch.count_nonzero(observed.targets) == 0
        return {"scope": "literal zero-target equation", "status": "PASS"}
    if profile == "duplicates-block":
        x = observed.inputs.numpy()
        rows = np.isfinite(x[:, 0]) & np.isfinite(x[:, 1])
        assert np.array_equal(x[rows, 0], x[rows, 1])
        assert np.array_equal(x[rows, 0], clean.inputs.numpy()[rows, 0])
        return {
            "scope": "literal duplicated unmasked values",
            "status": "PASS",
            "eligible_rows": int(rows.sum()),
        }
    if profile == "typed-self-mnar":
        expected = np.searchsorted(
            np.array([-3.0, 0.0, 3.0]), clean.inputs[:, 1].numpy(), side="left"
        )
        assert np.array_equal(observed.inputs[:, 1].numpy(), expected)
        return {
            "scope": "literal ordinal bins; mask distribution checked by retained replay",
            "status": "PASS",
        }
    return {
        "scope": "composition transport/replay; primitive proofs linked separately",
        "status": "NOT_MEASURED",
    }


def verify_case(folder, clean, request, seq, profile):
    phases = {}
    counts = {
        "proposed": 1,
        "transform_attempted": 0,
        "transformed": 0,
        "committed": 0,
        "rejected": 0,
        "queued": 0,
        "yielded": 0,
        "acknowledged": 0,
        "skipped": 0,
        "trained": 0,
    }
    record = {"phase_seconds": phases, "counts": counts, "status": "STARTED"}
    observation = g.OrderedObservationRequest.from_sequence(seq, seed=103)
    requested = replace(request, observation=observation)
    write(folder / "request.json", asdict(requested))
    counts["transform_attempted"] = 1
    try:
        observed = timed(
            phases,
            "observation_and_internal_validation",
            lambda: observation.apply(clean, p.CausalLimits()),
        )
    except (ValueError, RuntimeError) as error:
        record.update(status="REJECTED", reason=f"{type(error).__name__}: {error}")
        result = timed(
            phases,
            "offline_failure_and_evidence",
            lambda: g.run_generation(requested, folder / "offline"),
        )
        assert result.failed == 1
        assert result.completed == 0
        failures = []
        for log in (folder / "offline").rglob("*.jsonl"):
            for line in log.read_text().splitlines():
                event = json.loads(line)
                if event.get("source_evidence_version"):
                    payload = g.load_observation_failure_source(event, log, requested)
                    failures.append({"event": event, "source_json": payload})
        assert failures, "realized source failure custody absent"
        write(folder / "failure-custody.json", failures)
        counts["rejected"] = 1
        record["failure_custody"] = "PASS"
        return record, None
    counts["transformed"] = 1
    timed(phases, "explicit_validation", lambda: p.validate_observation_sequence(observed))
    record["oracle"] = oracle(profile, clean, observed)
    changed = clean.targets.clone()
    changed[clean.query_indices] = (
        (changed[clean.query_indices] + 1) % len(clean.classes)
        if clean.classes
        else changed[clean.query_indices] + 123.0
    )
    mutated = observation.apply(replace(clean, targets=changed), p.CausalLimits())
    torch.testing.assert_close(mutated.inputs, observed.inputs, rtol=0, atol=0, equal_nan=True)
    record["query_label_input_invariance"] = "PASS"
    archive = folder / "manual.zip"
    timed(
        phases,
        "save",
        lambda: g.save_group(archive, [(request.start, observed)], max_bytes=request.max_bytes),
    )
    saved = timed(phases, "load", lambda: next(g.load_group(archive)))
    equal(saved, observed)
    result = timed(
        phases, "offline_generate_and_save", lambda: g.run_generation(requested, folder / "offline")
    )
    assert result.completed == 1
    assert result.failed == 0
    counts["committed"] = 1
    offline = next(g.load_group(next((folder / "offline").rglob("data-*.zip"))))
    equal(offline, saved)
    resumed = timed(
        phases, "offline_resume", lambda: g.run_generation(requested, folder / "offline")
    )
    assert resumed.attempted == 0
    online, state = timed(phases, "online_generate_yield_ack_resume", lambda: one_online(requested))
    equal(online, saved)
    counts.update(
        queued=1,
        yielded=1,
        acknowledged=state["acknowledged"],
        skipped=state["acknowledged"],
        trained=state["trained"],
    )
    record.update(
        status="COMMITTED",
        metrics=metrics(saved),
        online_state=state,
        archive_bytes=archive.stat().st_size,
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        source_task_id=clean.source_task_id,
        observed_task_id=saved.source_task_id,
        source_acceptance="UNASSESSED",
        requested_task_type=saved.task_type,
    )
    # Full archives retain all rows; the published excerpt is explicitly first eight only.
    indices = list(range(min(8, len(saved.inputs))))
    write(folder / "pre-inspection.json", record)
    graph = p.explain_generation(saved, indices)
    write(folder / "inspection.json", graph)
    record["inspection"] = {"rows": indices, "nodes": len(graph["nodes"])}
    record["rows_excerpt"] = {
        "raw": clean.inputs[:8].tolist(),
        "observed": [
            [None if torch.isnan(v) else float(v) for v in row] for row in saved.inputs[:8]
        ],
        "targets": saved.targets[:8].tolist(),
        "context_indices": saved.context_indices.tolist(),
        "query_indices": saved.query_indices.tolist(),
    }
    return record, saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=1000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    definitions = list(cases(ROOT))
    if len(definitions) > args.limit:
        raise ValueError("explicit case cap is smaller than the frozen manifest")
    manifest = {
        "version": "joint-observation-qualification-v1",
        "source_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "driver_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(__file__).parent.glob("*.py")
        },
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cases": [
            {"family": f, "profile": pr, "seed": s, "exclusion": e}
            for f, pr, s, _, _, e in definitions
        ],
    }
    write(args.out / "manifest.json", manifest)
    held, source_cache, records = {}, {}, []
    for index, (family, profile, seed, request, seq, exclusion) in enumerate(definitions):
        folder = args.out / f"{index:04d}-{family}-{profile}-{seed}"
        folder.mkdir()
        base = {"index": index, "family": family, "profile": profile, "seed": seed}
        if exclusion:
            record = {**base, "status": "EXCLUDED", "reason": exclusion, "counts": {"proposed": 0}}
        else:
            key = family, seed
            if key not in source_cache:
                phases = {}
                source, state = timed(
                    phases,
                    "source_construction_generation_and_delivery",
                    lambda request=request: one_online(request),
                )
                source_cache[key] = source
                write(
                    folder / "source-materialization.json",
                    {
                        "phase_seconds": phases,
                        "online_state": state,
                        "request": asdict(request),
                        "source_task_id": source.source_task_id,
                    },
                )
                g.save_group(
                    folder / "source.zip", [(request.start, source)], max_bytes=request.max_bytes
                )
            try:
                record, task = verify_case(folder, source_cache[key], request, seq, profile)
                record.update(base)
                if task is not None:
                    held.setdefault(key, []).append((profile, task))
            except Exception as error:
                progress = folder / "pre-inspection.json"
                prior = json.loads(progress.read_text()) if progress.exists() else {}
                record = {
                    **prior,
                    **base,
                    "status": "VERIFIER_FAILURE",
                    "error": f"{type(error).__name__}: {error}",
                }
            write(folder / "result.json", record)
        records.append(record)
        print(index, family, profile, record["status"], flush=True)
    comparisons = []
    for (family, seed), tasks in held.items():
        comparisons.append(
            {
                "family": family,
                "seed": seed,
                "profiles": [a for a, _ in tasks],
                "agreement": g.task_agreement_report([b for _, b in tasks]),
                "duplicates": g.near_duplicate_report([b for _, b in tasks]),
            }
        )
    write(args.out / "comparisons.json", comparisons)
    write(args.out / "results.json", records)
    failed = sum(r["status"] == "VERIFIER_FAILURE" for r in records)
    print(f"Completed {len(records)} cells; verifier failures={failed}")
    raise SystemExit(bool(failed))


if __name__ == "__main__":
    main()
