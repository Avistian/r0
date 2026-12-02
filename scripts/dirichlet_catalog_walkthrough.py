"""Finite public per-table Dirichlet catalog receipts with independent integer choice checks."""

import argparse
import hashlib
import json
import math
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path

import torch

from r0.modules import generation as g
from r0.modules import priors as p


def request():
    functions = p.JointFunctionPrior(
        functions="lin,quad", matrix=p.JointMatrixPrior(families=("gaussian",))
    )
    source = p.ConvertedGraphRequest(
        p.AttachmentGraphPrior(nodes=3),
        (("a", "b"), ("c", "d")),
        rows=24,
        context_rows=12,
        calibration_rows=8,
        width_prior=p.JointWidthPrior(low=1, high=2),
        function_prior=functions,
        root_prior=p.JointRootPrior(families=("gaussian",), function=functions),
        converter_prior=p.CategoricalConverterPrior(
            modes=("neighbor_id", "softmax_id"),
            function=functions,
            embeddings=p.JointRootPrior(families=("gaussian",), function=functions),
        ),
        pipeline_prior=p.JointPipelinePrior(
            channel_importance=False,
            l2_normalization=False,
            converter=p.JointNumericalConverterPrior(
                allow_kumaraswamy=False, allow_activation=False
            ),
        ),
        categorical_policy=p.DirichletCatalogPolicy(3.0, 5.0).encode(),
    )
    construction = g.per_task_construction(
        g.GraphConstruction(
            json.dumps({"topology": "sampled-converted", "request": asdict(source)}), 13
        )
    )
    return g.RunRequest(
        source.task(),
        seed=7,
        count=4,
        group_size=4,
        max_seconds=180,
        max_bytes=32_000_000,
        construction=construction,
    )


def verify_catalog(record, name):
    indices = [i for i, pref in enumerate(record["preferences"]) if pref["request"]["name"] == name]
    assert len(indices) == 1
    index = indices[0]
    pref = record["preferences"][index]
    masses = pref["weights"]["draws"]
    assert pref["weights"]["version"] == "dirichlet-catalog-weights-v1"
    exact = [Fraction(v) for v in masses]
    total = sum(exact)
    selected = []
    for draw in record["draws"]:
        if draw["request"]["name"] != name:
            continue
        assert draw["preference"] == index
        threshold = Fraction(draw["unit"]) * total
        accumulated = Fraction(0)
        wanted = None
        for i, mass in enumerate(exact):
            accumulated += mass
            if threshold < accumulated:
                wanted = i
                break
        assert draw["index"] == wanted
        selected.append({"unit": draw["unit"], "index": wanted, "value": draw["value"]})
    assert len(selected) >= 2
    return {
        "name": name,
        "gamma_draws": masses,
        "total_concentration": pref["weights"]["concentration"],
        "normalized_masses": [x / math.fsum(masses) for x in masses],
        "selections": selected,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    run = request()
    (args.out / "request.json").write_text(json.dumps(asdict(run), indent=2) + "\n")
    result = g.run_generation(run, args.out / "saved")
    assert result.completed == 4
    assert result.failed == 0
    saved = list(g.load_group(next((args.out / "saved").rglob("data-*.zip"))))
    rows = []
    with g.OnlineDatasetStream(run) as stream:
        for task in saved:
            item = next(stream)
            assert torch.equal(task.inputs, item.task.inputs)
            assert torch.equal(task.targets, item.task.targets)
            assert task.recipe_json == item.task.recipe_json
            record = json.loads(task.recipe_json)["recipe"]
            catalogs = record["registry"]["decisions"]["categorical"]
            function_records = [node["equation"]["function"] for node in record["recipe"]["nodes"]]
            rows.append(
                {
                    "task_id": item.task_id,
                    "catalogs": [
                        verify_catalog(catalogs, name)
                        for name in ("random_function_fct_type", "cat_mode")
                    ],
                    "frozen_functions_sha256": hashlib.sha256(
                        json.dumps(function_records, sort_keys=True).encode()
                    ).hexdigest(),
                    "saved_online": "PASS",
                    "archive_replay": "PASS",
                }
            )
            stream.acknowledge(item.task_id, used_for_training=False)
    for position in (0, 1):
        assert len({tuple(row["catalogs"][position]["gamma_draws"]) for row in rows}) == 4
    assert len({row["frozen_functions_sha256"] for row in rows}) == 4
    assert g.run_generation(run, args.out / "saved").attempted == 0
    report = {
        "cases": rows,
        "resume_new_attempts": 0,
        "training": "NOT_RUN",
        "source_concentrations": "UNDISCLOSED; caller3.0/5.0 are explicit total concentrations",
        "source_rng_trajectory": "NOT_CLAIMED",
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Four actual fresh tables passed Gamma/CDF, function variation, saved/online and resume")


if __name__ == "__main__":
    main()
