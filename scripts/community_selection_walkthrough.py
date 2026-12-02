"""Inspect four actual community-selected tasks with scalar graph and CPM oracles."""

import argparse
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

import torch

from r0.modules import generation as g
from r0.modules import priors as p

ROOT = Path(__file__).resolve().parents[1]


def inspect(graph: p.DiverseObservationRecipe) -> dict[str, object]:
    assert isinstance(graph.plan, p.CommunitySelectionPlan)
    assert isinstance(graph.selection, p.CommunitySelection)
    columns = list(zip(*graph.calibration, strict=True))
    centered = [tuple(x - math.fsum(c) / len(c) for x in c) for c in columns]
    expected = []
    for i, a in enumerate(centered):
        row = []
        for j, b in enumerate(centered):
            denominator = math.sqrt(math.fsum(x * x for x in a) * math.fsum(x * x for x in b))
            value = (
                abs(math.fsum(x * y for x, y in zip(a, b, strict=True)) / denominator)
                if denominator
                else 0.0
            )
            row.append(value if i != j and value > graph.plan.edge_threshold else 0.0)
        expected.append(row)
    error = max(
        abs(a - b)
        for row, oracle in zip(graph.selection.adjacency, expected, strict=True)
        for a, b in zip(row, oracle, strict=True)
    )
    assert error < 1e-12
    quality = math.fsum(
        expected[a][b] - graph.plan.resolution
        for c in graph.selection.communities
        for a in c
        for b in c
        if a < b
    )
    assert math.isclose(quality, graph.selection.quality, abs_tol=1e-12)
    connected = []
    for c in graph.selection.communities:
        seen = {c[0]}
        while True:
            reached = seen | {v for u in seen for v in c if expected[u][v] > 0}
            if reached == seen:
                break
            seen = reached
        connected.append(len(seen) == len(c))
    if graph.plan.method == "leiden":
        assert all(connected)
    return {
        "scalar_correlation_max_error": error,
        "scalar_cpm_quality": quality,
        "communities_connected": connected,
        "selection": asdict(graph.selection),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    records = []
    for method in ("louvain", "leiden"):
        config = ROOT / f"configs/generation/{method}-observations-cpu.json"
        request = g.load_request(config)
        folder = out / method
        run = g.run_generation(request, folder)
        assert run.completed == 2
        assert run.failed == 0
        with g.OnlineDatasetStream(request, workers=1) as stream:
            for path in sorted(folder.rglob("data-*.zip")):
                task = next(g.load_group(path))
                graph = p.recipe_from_dict(json.loads(task.recipe_json)["recipe"])
                assert isinstance(graph, p.DiverseObservationRecipe)
                record = inspect(graph)
                item = next(stream)
                assert torch.equal(item.task.inputs, task.inputs)
                assert torch.equal(item.task.targets, task.targets)
                assert item.task.recipe_json == task.recipe_json
                stream.acknowledge(item.task_id, used_for_training=False)
                records.append(
                    {
                        **record,
                        "method": method,
                        "task_id": item.task_id,
                        "saved_online_identity": "PASS",
                        "archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    }
                )
            assert stream.state_dict()["trained"] == 0
        assert g.run_generation(request, folder).attempted == 0
    files = [
        Path(__file__),
        *ROOT.glob("configs/generation/*-observations-cpu.json"),
        *ROOT.glob("src/r0/modules/priors/lib/community_*.py"),
    ]
    report = {
        "inventory_ids": ["OP.selection.04", "OP.selection.05"],
        "tasks": records,
        "trained_tasks": 0,
        "resume_new_tasks": 0,
        "files": {
            str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files
        },
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
