"""One bounded audit batch; retained errors are observations, never implicit retries."""

import hashlib
import json
import resource
import sys
import time
from dataclasses import fields, replace
from pathlib import Path


def digest(value):
    return hashlib.sha256(value).hexdigest()


def run(job, out):
    import numpy as np
    import torch

    from r0.modules import generation as g
    from r0.modules.generation.lib.requests import generate_requested, record_matches

    torch.set_num_threads(1)
    results = out / "events.jsonl"

    def emit(event):
        with results.open("a") as stream:
            stream.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()

    for spec in job["tasks"]:
        folder = out / str(spec["task_id"])
        folder.mkdir()
        base = dict(job=job["id"], family=job["family"], **spec)
        emit({**base, "stage": "attempted"})
        start = time.perf_counter()
        stage = "request"
        try:
            request = g.request_from_dict(spec["request"])
            (folder / "request.json").write_text(json.dumps(spec["request"], indent=2))
            stage = "generation"
            task = generate_requested(request, spec["task_id"])
            generation_seconds = time.perf_counter() - start
            emit({**base, "stage": "materialized", "generation_seconds": generation_seconds})
            stage = "validation"
            assert record_matches(json.loads(task.recipe_json), request, spec["task_id"])
            x, y = task.inputs.cpu().numpy(), task.targets.cpu().numpy()
            assert np.isfinite(y).all()
            assert not np.isinf(x).any()
            assert x.shape == (spec["rows"], spec["features"])
            assert task.task_type == spec["task_type"]
            context, query = task.context_indices.tolist(), task.query_indices.tolist()
            assert set(context).isdisjoint(query)
            assert len(context) + len(query) == len(x)
            view = task.episode().predictor_view()
            visible_fields = [f.name for f in fields(view)]
            assert not {"query_targets", "recipe_json", "mechanism_json"} & set(visible_fields)
            changed = replace(
                task.episode(), query_targets=tuple(reversed(task.episode().query_targets))
            )
            assert changed.predictor_view() == view
            # PredictorView provides schema/context/query only, not generator metadata.
            (folder / "predictor-fields.json").write_text(json.dumps(visible_fields))
            means = np.nanmean(x, axis=0)
            clean = np.nan_to_num(x, nan=0.0)
            std = np.nanstd(x, axis=0)
            nonconstant = np.flatnonzero(std > 1e-12)
            correlation = 0.0
            if len(nonconstant) > 1:
                c = np.corrcoef(clean[:, nonconstant], rowvar=False)
                correlation = float(np.abs(c[np.triu_indices(len(c), 1)]).mean())
            counts = (
                np.bincount(y.astype(int), minlength=len(task.classes)).tolist()
                if task.classes
                else []
            )
            mechanism = json.loads(task.mechanism_json)
            signature = digest(json.dumps(mechanism, sort_keys=True).encode())
            stats = dict(
                generation_seconds=generation_seconds,
                task_hash=digest(x.tobytes() + y.tobytes()),
                mechanism_hash=signature,
                missing_fraction=float(np.isnan(x).mean()),
                constant_features=int((std <= 1e-12).sum()),
                max_abs_feature=float(np.max(np.abs(clean))),
                mean_abs_feature_correlation=correlation,
                target_std=float(np.std(y)),
                constant_target=bool(np.all(y == y[0])),
                class_counts=counts,
                context_classes=sorted(set(y[context].tolist())) if counts else [],
                query_classes=sorted(set(y[query].tolist())) if counts else [],
                feature_mean=means.tolist(),
                feature_std=std.tolist(),
                feature_kinds=[v.kind for v in task.feature_schema],
                finite_target=True,
                predictor_isolation="PASS",
            )
            stage = "saving"
            g.save_group(folder / "task.zip", [(spec["task_id"], task)], max_bytes=8 * 1024**2)
            loaded = next(g.load_group(folder / "task.zip"))
            assert loaded.recipe_json == task.recipe_json
            assert torch.allclose(loaded.inputs, task.inputs, equal_nan=True, rtol=0, atol=0)
            assert torch.equal(loaded.targets, task.targets)
            (folder / "recipe.json").write_text(task.recipe_json)
            (folder / "mechanism.json").write_text(task.mechanism_json)
            sample = [
                {"x": [None if np.isnan(v) else float(v) for v in row], "y": float(target)}
                for row, target in zip(x[:8], y[:8], strict=True)
            ]
            (folder / "sample.json").write_text(json.dumps(sample, indent=2))
            stats.update(
                saved_seconds=time.perf_counter() - start,
                archive_bytes=(folder / "task.zip").stat().st_size,
            )
            emit({**base, "stage": "saved", **stats})
            if spec.get("inspect"):
                stage = "inspection"
                graph = g.explain_requested_task(request, task, [0])
                (folder / "graph.json").write_text(json.dumps(graph, default=str))
                emit({**base, "stage": "inspected", "nodes": len(graph.get("nodes", []))})
            if spec.get("replay"):
                stage = "replay"
                replay = generate_requested(request, spec["task_id"])
                assert torch.allclose(replay.inputs, task.inputs, equal_nan=True, rtol=0, atol=0)
                assert torch.equal(replay.targets, task.targets)
                assert replay.recipe_json == task.recipe_json
                emit({**base, "stage": "replayed", "match": True})
        except Exception as exc:
            emit(
                {
                    **base,
                    "stage": "error",
                    "at": stage,
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:4000],
                    "elapsed_seconds": time.perf_counter() - start,
                }
            )
    (out / "memory.json").write_text(
        json.dumps(
            {
                "peak_self_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "scope": "whole batch process incl imports; no concurrent children",
            }
        )
    )


if __name__ == "__main__":
    # Hard address-space/file-size/CPU guards complement the parent's wall watchdog.
    resource.setrlimit(resource.RLIMIT_AS, (6 * 1024**3, 6 * 1024**3))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024**2, 16 * 1024**2))
    resource.setrlimit(resource.RLIMIT_CPU, (35, 36))
    destination = Path(sys.argv[2])
    run(json.loads(Path(sys.argv[1]).read_text()), destination)
