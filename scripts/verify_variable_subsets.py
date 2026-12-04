"""Independent graph-distance and shared-probe witness for variable subset policies."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch

from r0.modules import generation as g
from r0.modules import priors as p


def write(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    root = p.FunctionalCausalNode(
        (), p.FrozenLinearFunction(((1.0,),)), p.JointRootBase("gaussian", 1)
    )
    unrelated = p.FunctionalCausalNode(
        (), p.FrozenLinearFunction(((1.0,),)), p.JointRootBase("gaussian", 1)
    )
    child = p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((2.0,),)))
    target = p.FunctionalCausalNode((2,), p.FrozenLinearFunction(((1.0,),)))
    source = p.FunctionalCausalRecipe(
        p.LinearRecipe(rows=96, context_rows=64, features=1, signal_features=1, active_features=1),
        (root, unrelated, child, target),
        ((0, 0),),
        ((3, 0),),
    )
    candidates = (((0, 0),), ((1, 0),), ((2, 0),), ((3, 0),), ((99, 0),))
    write(out / "manifest.json", dict(source=asdict(source), candidates=candidates, seed=4))
    protocol = g.LearningCurveProtocol(
        train_sizes=(16,),
        validation_rows=16,
        repeats=1,
        max_rows=128,
        forest_trees=4,
        forest_depth=3,
    )
    solvability = g.SolvabilitySelectionPlan(
        protocol,
        "linear",
        16,
        (0.1, 0.5),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        3,
    )
    summaries = {}
    for mode, hops, policy in (
        ("random", None, None),
        ("graph-aware", 1, None),
        ("solvability-aware", None, solvability),
    ):
        plan = g.VariableSubsetPlan(mode, 3, hops, 96, 64, policy)
        receipt = g.select_variable_subsets(source, candidates, plan, seed=4)
        write(out / f"{mode}.json", asdict(receipt))
        # Enumerated path oracle on this literal graph: 0--2--3, isolated 1.
        assert tuple(c.graph_distances for c in receipt.candidates[:3]) == ((2,), (None,), (1,))
        if mode == "graph-aware":
            assert receipt.selected_indices == (2,)
        elif mode == "random":
            assert set(receipt.selected_indices) == {0, 1, 2}
        else:
            evidence = json.loads(receipt.solvability_json)
            for probe in evidence["probes"]:
                if probe["status"] == "available":
                    # Classification/bounded regression losses remain the public protocol's.
                    losses = probe["folds"]
                    constant = sum(sum(f["constant_losses"]) for f in losses)
                    model = sum(sum(f["model_losses"]) for f in losses)
                    assert abs(probe["skill"] - (1 - model / constant)) < 1e-12
        matches = 0
        for index, recipe in zip(
            receipt.selected_indices, receipt.selected_recipes(source), strict=True
        ):
            task = p.generate_task(recipe, seed=81, task_id=2)
            archive = out / f"{mode}-{index}.zip"
            g.save_group(archive, [(2, task)], max_bytes=1024**2)
            stored = next(g.load_group(archive))
            request = g.RunRequest(
                recipe, seed=81, start=2, count=1, max_seconds=30, max_bytes=1024**2
            )
            with g.OnlineDatasetStream(request) as stream:
                item = next(stream)
                assert torch.equal(item.task.inputs, stored.inputs)
                assert torch.equal(item.task.targets, stored.targets)
                stream.acknowledge(item.task_id, used_for_training=False)
            matches += 1
        summaries[mode] = dict(
            requested_candidates=len(candidates),
            selected=receipt.selected_indices,
            unfilled=receipt.unfilled,
            statuses=[c.status for c in receipt.candidates],
            archive_online_matches=matches,
            costs=dict(receipt.costs),
        )
    summary = dict(
        modes=summaries,
        literal_graph_distances=[2, None, 1],
        trained=0,
        production_sha256=hashlib.sha256(
            Path("src/r0/modules/generation/lib/variable_subsets.py").read_bytes()
        ).hexdigest(),
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    write(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
