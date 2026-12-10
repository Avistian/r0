"""Save three real generator episodes, independent arithmetic and controlled comparisons."""

import argparse
import json
import math
import resource
import subprocess
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch

from r0.modules.episodes import TaskType
from r0.modules.generation import save_group
from r0.modules.model import (
    LearnerConfig,
    TinyLearner,
    inspection_html,
    replay_inspection,
    save_inspection,
)
from r0.modules.priors import LinearRecipe, generate_task


def write(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    model = TinyLearner(LearnerConfig(), rng=torch.Generator().manual_seed(31)).eval()
    summary = {}
    kinds: tuple[TaskType, ...] = ("regression", "binary", "multiclass")
    for kind in kinds:
        recipe = LinearRecipe(
            rows=16,
            context_rows=8,
            features=4,
            signal_features=3,
            active_features=2,
            task_type=kind,
            classes={"regression": 0, "binary": 2, "multiclass": 3}[kind],
        )
        task = generate_task(recipe, seed=31, task_id=0)
        episode = task.episode()
        full_view = episode.predictor_view()
        view = replace(full_view, queries=full_view.queries[:4])
        path = out / kind
        started = time.perf_counter()
        inspection = save_inspection(model, view, path)
        elapsed = time.perf_counter() - started
        save_group(path / "privileged-task.zip", [(0, task)], max_bytes=4 * 1024**2)
        write(
            path / "generation.json",
            dict(
                seed=31,
                task_id=0,
                recipe=asdict(recipe),
                query_selection="first four query IDs in recorded split; full task retained",
                recipe_record=json.loads(task.recipe_json),
                source_task_id=episode.source_task_id,
                episode_id=episode.episode_id,
            ),
        )
        (path / "forward.html").write_text(inspection_html(inspection, model.config))
        replay_inspection(path)
        timings = []
        with torch.no_grad():
            for _ in range(5):
                start = time.perf_counter()
                model.forward(view)
                timings.append(time.perf_counter() - start)
        expected = inspection.prediction.values
        permutations = model.forward(
            replace(view, context=view.context[::-1], context_targets=view.context_targets[::-1])
        ).values
        chunks = torch.cat(
            [model.forward(replace(view, queries=(query,))).values for query in view.queries]
        )
        changed = model.forward(replace(view, context_targets=view.context_targets[::-1])).values
        torch.testing.assert_close(permutations, expected, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(chunks, expected, rtol=1e-5, atol=1e-6)
        # Independent Python scalar arithmetic on an actual captured attention head.
        t = inspection.tensors
        query = t["icl.0.q"][0, 8].cpu().numpy().tolist()
        keys = t["icl.0.k"][0].cpu().numpy().tolist()
        values = t["icl.0.v"][0].cpu().numpy().tolist()
        scores = [
            sum(a * b for a, b in zip(query, key, strict=True)) / math.sqrt(len(query))
            for key in keys
        ]
        e = [math.exp(s - max(scores)) for s in scores]
        weights = [x / sum(e) for x in e]
        readout = sum(w * v[0] for w, v in zip(weights, values, strict=True))
        observed = float(t["icl.0.readout"][0, 8, 0])
        assert math.isclose(readout, observed, abs_tol=1e-6)
        write(
            path / "hand-calculation.json",
            dict(
                query=query,
                keys=keys,
                values=values,
                scores=scores,
                weights=weights,
                readout_coordinate_zero=readout,
                observed=observed,
                tolerance=1e-6,
                illustrative_zero_query=dict(
                    q=0, keys=[0, 1], values=[2, 4], weights=[0.5, 0.5], result=3
                ),
            ),
        )
        comparisons = dict(
            context_permutation_max_error=float((expected - permutations).abs().max()),
            query_chunk_max_error=float((expected - chunks).abs().max()),
            changed_context_label_max_difference=float((expected - changed).abs().max()),
        )
        write(path / "comparisons.json", comparisons)
        summary[kind] = dict(
            parameters=sum(p.numel() for p in model.parameters()),
            forward_seconds=timings,
            inspection_and_save_seconds=elapsed,
            values=expected.cpu().numpy().tolist(),
            classes=view.classes,
            peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            rss_scope="Linux process high-water mark, includes imports and generation",
            comparisons=comparisons,
        )
    write(
        out / "summary.json",
        dict(
            source=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            initialization_seed=31,
            threads=1,
            config=asdict(model.config),
            examples=summary,
            hosted_colab="NOT_RUN",
            training="NOT_RUN",
            gpu="NOT_RUN",
        ),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
