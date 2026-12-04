"""Finite authored forest/P1-law-MLP mixture; no TabPFN model or predictions."""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from r0.modules import generation as g
from r0.modules import priors as p

COMPANION = "p1-tnlu-weight-mlp-companion-r0-v1"
FOREST = "tabforest-bounded-companion-r0-v1"


def request() -> g.RunRequest:
    task = p.LinearRecipe(
        rows=128,
        context_rows=96,
        features=4,
        signal_features=4,
        active_features=4,
        task_type="binary",
        classes=2,
        separation=1.0,
    )
    prior = p.network_source_hyperprior(
        p.NetworkSamplingRequest(
            4, (1,), families=("dense",), activations=(p.CausalActivation("tanh"),)
        ),
        source="p1-paper",
    )
    # Deliberately authored finite architecture; retain only the named P1 weight hyperlaw.
    prior = replace(
        prior,
        depth=p.NetworkScalarPrior("fixed", 2.0, 2.0),
        width=p.NetworkScalarPrior("integer-uniform", 3.0, 6.0),
    )
    controls = dict(
        topology="network-hyperprior", task=asdict(task), root=None, hyperprior=asdict(prior)
    )
    construction = g.per_task_construction(g.GraphConstruction(json.dumps(controls), 73))
    neural = g.request_from_dict(
        dict(
            construction=asdict(construction),
            seed=31,
            count=1,
            max_seconds=60,
            max_bytes=8 * 1024**2,
        )
    )
    forest = g.RunRequest(
        p.TabForestRecipe(
            rows=128,
            context_rows=96,
            min_features=4,
            max_features=4,
            max_classes=3,
            min_depth=2,
            max_depth=2,
            base_size=32,
            categorical_x=False,
        ),
        seed=31,
        count=1,
        max_seconds=60,
        max_bytes=8 * 1024**2,
    )
    return g.categorical_source_request(
        ((COMPANION, 1, neural), (FOREST, 1, forest)),
        seed=87,
        selector_seed=29,
        count=12,
        group_size=4,
        max_seconds=180,
        max_bytes=32 * 1024**2,
        require_fresh=True,
    )


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    run = request()
    manifest = dict(
        profile="authored-f1-composition-witness-r0-v1",
        request=asdict(run),
        weights_status="AUTHORED_1_TO_1_SOURCE_WEIGHTS_UNKNOWN",
        companion_status="P1_WEIGHT_LAW_COMPONENT_NOT_FULL_TABPFN_PRIOR",
        requested_ids=list(range(run.count)),
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    summary = g.run_generation(run, out / "saved")
    resumed = g.run_generation(run, out / "saved")
    assert summary.failed == 0
    assert summary.pending == 0
    assert summary.completed == run.count
    assert resumed.attempted == 0
    tasks = {}
    selections = []
    for archive in sorted((out / "saved").rglob("data-*.zip")):
        for task in g.load_group(archive):
            record = json.loads(task.recipe_json)
            selection = record["outer_selection"]
            task_id = selection["task_id"]
            assert task_id not in tasks
            tasks[task_id] = task
            # Independent integer-ticket reconstruction, followed by literal 1:1 threshold.
            rng = np.random.Generator(
                np.random.PCG64(np.random.SeedSequence([0x4F55544552, 29, 87, task_id]))
            )
            ticket = int(rng.integers(2))
            expected = sorted((COMPANION, FOREST))[ticket]
            assert selection["ticket"] == ticket
            assert selection["selected"] == expected
            selections.append(
                dict(
                    task_id=task_id,
                    selected=expected,
                    ticket=ticket,
                    source_task_id=task.source_task_id,
                    task_type=task.task_type,
                    rows=len(task.inputs),
                    features=task.inputs.shape[1],
                )
            )
    assert len(tasks) == run.count
    matches = 0
    with g.OnlineDatasetStream(run, workers=2) as stream:
        for item in stream:
            saved = tasks[item.task_id]
            assert item.task.source_task_id == saved.source_task_id
            assert torch.equal(item.task.inputs, saved.inputs)
            assert torch.equal(item.task.targets, saved.targets)
            assert (
                json.loads(item.task.recipe_json)["outer_selection"]
                == json.loads(saved.recipe_json)["outer_selection"]
            )
            stream.acknowledge(item.task_id, used_for_training=False)
            matches += 1
    counts = dict(Counter(record["selected"] for record in selections))
    (out / "selections.json").write_text(
        json.dumps(sorted(selections, key=lambda x: x["task_id"]), indent=2) + "\n"
    )
    result = dict(
        requested=run.count,
        saved=summary.completed,
        failed=summary.failed,
        pending=summary.pending,
        online_matches=matches,
        resume_attempted=resumed.attempted,
        observed_component_counts=counts,
        all_components_observed=set(counts) == {COMPANION, FOREST},
        trained=0,
        no_tabpfn_predictions=True,
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
