"""Finite equal SCM/BNN mixture; authored component profiles and source 1:1 weights."""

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

COMPANION = "p1-bnn-bounded-r0-v1"
SCM = "p1-scm-bounded-r0-v1"


def request() -> g.RunRequest:
    common_limits = p.CausalLimits(parameters=20_000_000, working_bytes=4_294_967_296)
    task = p.LinearRecipe(
        rows=16,
        context_rows=8,
        features=2,
        signal_features=2,
        active_features=2,
        task_type="regression",
        classes=0,
        separation=1.0,
    )
    prior = p.network_source_hyperprior(
        p.NetworkSamplingRequest(
            2,
            (1,),
            families=("dense",),
            activations=(p.CausalActivation("tanh"),),
            limits=common_limits,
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
            causal_limits=asdict(common_limits),
            seed=31,
            count=1,
            max_seconds=60,
            max_bytes=8 * 1024**2,
        )
    )
    raw = json.loads(
        (
            Path(__file__).resolve().parents[1] / "configs/generation/p1-source-readout-cpu.json"
        ).read_text()
    )
    controls = json.loads(raw["construction"]["controls_json"])

    shared = controls["source"]["source"]["source"]["source"]["hyperprior"]
    shared["depth"] = asdict(p.NetworkScalarPrior("fixed", 2.0, 2.0))
    shared["width"] = asdict(p.NetworkScalarPrior("fixed", 6.0, 6.0))
    raw["construction"]["controls_json"] = json.dumps(controls)
    raw.update(seed=31, count=1, max_seconds=120)
    scm = g.request_from_dict(raw)
    return g.categorical_source_request(
        ((COMPANION, 1, neural), (SCM, 1, scm)),
        seed=87,
        selector_seed=29,
        count=12,
        group_size=4,
        max_seconds=180,
        max_bytes=32 * 1024**2,
        require_fresh=True,
        causal_limits=common_limits,
    )


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    run = request()
    manifest = dict(
        profile="p1-equal-scm-bnn-finite-witness-r0-v1",
        request=asdict(run),
        weights_status="SOURCE_1_TO_1_WITH_AUTHORED_BOUNDED_COMPONENT_PROFILES",
        companion_status="P1_WEIGHT_LAW_BNN_AND_INTERNAL_READOUT_SCM_WITH_AUTHORED_BOUNDED_ARCHITECTURES",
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
            expected = sorted((COMPANION, SCM))[ticket]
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
        inventory_ids=["P1.boundary.01"],
        requested=run.count,
        saved=summary.completed,
        failed=summary.failed,
        pending=summary.pending,
        online_matches=matches,
        resume_attempted=resumed.attempted,
        observed_component_counts=counts,
        all_components_observed=set(counts) == {COMPANION, SCM},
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
