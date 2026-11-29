"""Retain a bounded P2 topology census and literal task/archive checks, not a benchmark."""

import argparse
import json
import math
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def components_and_depth(parents):
    """Independent undirected traversal; do not trust the retained component spans."""
    neighbors = [set() for _ in parents]
    depths = []
    for child, sources in enumerate(parents):
        assert all(0 <= parent < child for parent in sources)
        depths.append(1 + max((depths[parent] for parent in sources), default=-1))
        for parent in sources:
            neighbors[child].add(parent)
            neighbors[parent].add(child)
    unseen, groups = set(range(len(parents))), []
    while unseen:
        pending, group = [min(unseen)], set()
        while pending:
            node = pending.pop()
            if node in group:
                continue
            group.add(node)
            pending.extend(neighbors[node] - group)
        unseen -= group
        groups.append(sorted(group))
    return groups, depths


def run(destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=False)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    results = []
    # Constant roots make every selected output an independently calculable
    # function of its actual ancestry. This is verification, not a training mix.
    root = p.FunctionalCausalNode(
        (),
        p.FrozenTreeFunction(1, ((0,),), ((0.0,),), (((2.0,), (2.0,)),)),
        p.JointRootBase("gaussian", 1),
    )
    edge = p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((1.25,),)))
    for engine in ("PCG64", "PCG64DXSM", "Philox", "SFC64", "MT19937"):
        for transform in ("gamma-odds-r0", "gamma-exp-r0"):
            for count in (1, 2, 3):
                for seed in (17, 29):
                    task_id = len(results)
                    record = dict(engine=engine, transform=transform, components=count, seed=seed)
                    try:
                        prior = p.TopologyHyperprior(
                            math.log(6),
                            math.log(24),
                            components=count,
                            gamma_shape=2.5,
                            gamma_rate=0.7,
                            probability_transform=transform,
                        )
                        request = p.HyperpriorGraphRequest(
                            p.LinearRecipe(
                                rows=16,
                                context_rows=8,
                                features=1,
                                signal_features=1,
                                active_features=1,
                            ),
                            prior,
                            root,
                            edge,
                        )
                        recipe = p.sample_hyperprior_graph(
                            request, rng=np.random.Generator(getattr(np.random, engine)(seed))
                        )
                        topology = recipe.topology
                        # Retain the actual draw before task execution, including failures.
                        record["recipe"] = asdict(recipe)
                        groups, depths = components_and_depth(topology.parents)
                        assert len(groups) == count
                        assert groups == [list(range(a, b)) for a, b in topology.components]
                        assert sum(map(len, topology.parents)) == len(depths) - count
                        task = p.generate_task(recipe, seed=seed, task_id=task_id)
                        expected = 2.0 * 1.25 ** depths[-1]
                        np.testing.assert_allclose(task.scores.numpy(), expected, rtol=1e-13)
                        np.testing.assert_array_equal(task.inputs.numpy(), 2.0)
                        path = destination / f"task-{task_id}.zip"
                        g.save_group(path, [(task_id, task)], max_bytes=8 * 1024**2)
                        loaded = next(g.load_group(path))
                        restored = p.recipe_from_dict(json.loads(loaded.recipe_json)["recipe"])
                        assert restored == recipe
                        replay = p.generate_task(restored, seed=seed, task_id=task_id)
                        for field in (
                            "inputs",
                            "targets",
                            "scores",
                            "context_indices",
                            "query_indices",
                        ):
                            assert torch.equal(getattr(loaded, field), getattr(replay, field))
                        record.update(
                            status="PASS",
                            nodes=len(depths),
                            depth=max(depths),
                            edges=len(depths) - count,
                            archive=path.name,
                        )
                    except Exception as exc:
                        record.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
                    results.append(record)
                    with (destination / "records.jsonl").open("a") as out:
                        out.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
    summary = dict(
        head=head,
        attempted=len(results),
        passed=sum(r["status"] == "PASS" for r in results),
        failures=[
            {k: v for k, v in r.items() if k != "recipe"} for r in results if r["status"] != "PASS"
        ],
        scope=(
            "bounded reconstruction, ancestry arithmetic and archive replay; "
            "not source fidelity or throughput"
        ),
    )
    (destination / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if summary["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="new directory; never overwrites evidence")
    run(parser.parse_args().destination)
