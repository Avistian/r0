"""Independent topology decisions and real per-task saved/online construction."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def controls():
    task = p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2)
    function = p.JointFunctionPrior(
        functions="lin", matrix=p.JointMatrixPrior(families=("gaussian",))
    )
    return {
        "topology": "chain-skip-geometry",
        "topology_prior": asdict(p.ChainSkipGraphPrior(5)),
        "task": asdict(task),
        "function_prior": asdict(function),
        "root_families": ["gaussian"],
        "width_prior": asdict(p.JointWidthPrior(low=1, high=2)),
        "calibration_rows": 4,
        "noise_scale": 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cases = []
    for nodes in range(3, 8):
        for seed in range(5):
            graph = p.sample_structural_graph(
                p.ChainSkipGraphPrior(nodes), rng=np.random.default_rng(seed)
            )
            oracle = np.random.default_rng(seed)
            expected = [()]
            decisions = []
            for child in range(1, nodes):
                selected = []
                for parent in range(child - 1):
                    draw = int(oracle.choice(2, p=(0.6, 0.4)))
                    decisions.append([parent, child, draw])
                    if draw:
                        selected.append(parent)
                expected.append((*selected, child - 1))
            assert graph.parents == tuple(expected)
            cases.append(
                {"nodes": nodes, "seed": seed, "decisions": decisions, "parents": graph.parents}
            )
    construction = g.per_task_construction(g.GraphConstruction(json.dumps(controls()), 31))
    raw_request = {
        "construction": asdict(construction),
        "seed": 19,
        "count": 2,
        "group_size": 1,
        "max_seconds": 180,
        "max_bytes": 32000000,
    }
    request = g.request_from_dict(raw_request)
    (args.out / "request.json").write_text(json.dumps(raw_request, indent=2) + "\n")
    result = g.run_generation(request, args.out / "archives")
    assert result.completed == 2
    assert result.failed == 0
    saved = []
    with g.OnlineDatasetStream(request) as stream:
        for path in sorted((args.out / "archives").rglob("data-*.zip")):
            task = next(g.load_group(path))
            item = next(stream)
            torch.testing.assert_close(item.task.inputs, task.inputs, rtol=0, atol=0)
            torch.testing.assert_close(item.task.targets, task.targets, rtol=0, atol=0)
            assert task.recipe_json == item.task.recipe_json
            record = json.loads(task.recipe_json)["recipe"]
            frozen = p.recipe_from_dict(record)
            assert frozen.replay() == frozen
            topology = record["topology"]
            decisions = [int(raw["values"][0]) for raw in topology["raw"]]
            cursor = iter(decisions)
            expected = [[]]
            for child in range(1, 5):
                expected.append(
                    [parent for parent in range(child - 1) if next(cursor)] + [child - 1]
                )
            assert expected == topology["parents"]
            saved.append(
                {
                    "task_id": item.task_id,
                    "source_task_id": task.source_task_id,
                    "parents": expected,
                    "skip_decisions": decisions,
                    "saved_online": "PASS",
                    "frozen_replay": "PASS",
                }
            )
            stream.acknowledge(item.task_id, used_for_training=False)
    assert saved[0]["source_task_id"] != saved[1]["source_task_id"]
    assert g.run_generation(request, args.out / "archives").attempted == 0
    case_files = []
    for nodes in range(3, 8):
        name = f"nodes-{nodes}.json"
        rows = [case for case in cases if case["nodes"] == nodes]
        (args.out / name).write_text(json.dumps(rows, indent=2) + "\n")
        case_files.append(name)
    report = {
        "conditional_topology": "MITRA-v2 section2.3; fixed3–7nodes, skip probability0.4",
        "node_count_sampling": "NOT_SPECIFIED; caller fixed count",
        "cases": case_files,
        "conditional_cases": len(cases),
        "delivery": saved,
        "resume": "PASS",
        "training": "NOT_RUN",
        "full_source_assembly": "NOT_VERIFIED",
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("25 conditional topology oracles and two saved/online per-task constructions passed")


if __name__ == "__main__":
    main()
