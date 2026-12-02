"""Literal readout and authored-edit equations through saved and online delivery."""

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch

from r0.modules import generation as g
from r0.modules import priors as p


def cases() -> list[tuple[str, str, p.CausalRecipe, float, float]]:
    controls = p.LinearRecipe(
        rows=32, context_rows=16, features=1, signal_features=1, active_features=1
    )
    root = p.CausalNode()
    effect = p.CausalNode(parents=(0,), weights=((2.0,),), bias=(1.0,), noise_scale=(0.0,))
    sibling = p.CausalNode(parents=(0,), weights=((3.0,),), bias=(-2.0,), noise_scale=(0.0,))
    base = p.CausalRecipe(
        task=controls,
        nodes=(root, effect, sibling),
        observed=((1, 0),),
        target=((2, 0),),
        normalize=False,
    )
    return [
        ("effect-to-cause", "R0.extension.09", replace(base, target=((0, 0),)), 0.5, -0.5),
        ("common-hidden-cause", "R0.extension.10", base, 1.5, -3.5),
        (
            "mechanism-edit",
            "R0.extension.23",
            replace(base, nodes=(root, replace(effect, weights=((4.0,),)), sibling)),
            0.75,
            -2.75,
        ),
        (
            "acyclic-graph-edit",
            "R0.extension.24",
            replace(base, nodes=(root, effect, replace(sibling, parents=(1,)))),
            3.0,
            -2.0,
        ),
        ("readout-edit", "R0.extension.25", replace(base, observed=((0, 0),)), 3.0, -2.0),
    ]


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    records = []
    for name, inventory, recipe, slope, offset in cases():
        folder = out / name
        request = g.RunRequest(recipe, seed=29, count=2, max_seconds=90, max_bytes=8_000_000)
        folder.mkdir()
        (folder / "request.json").write_text(json.dumps(asdict(request), indent=2) + "\n")
        result = g.run_generation(request, folder / "saved")
        assert result.completed == 2
        assert result.failed == 0
        errors = []
        with g.OnlineDatasetStream(request, workers=1) as stream:
            for path in sorted((folder / "saved").rglob("data-*.zip")):
                for saved in g.load_group(path):
                    item = next(stream)
                    x = saved.inputs[:, 0]
                    assert float(x.std()) > 0
                    # Independently derived scalar identities from H,2H+1,3H-2.
                    expected = torch.tensor(
                        [slope * float(v) + offset for v in x], dtype=torch.float64
                    )
                    error = float(torch.max(torch.abs(saved.targets - expected)))
                    assert error < 1e-12
                    errors.append(error)
                    assert torch.equal(saved.inputs, item.task.inputs)
                    assert torch.equal(saved.targets, item.task.targets)
                    assert saved.recipe_json == item.task.recipe_json
                    decoded = p.recipe_from_dict(json.loads(saved.recipe_json)["recipe"])
                    rebuilt = p.generate_task(decoded, seed=29, task_id=item.task_id)
                    assert torch.equal(saved.inputs, rebuilt.inputs)
                    assert torch.equal(saved.targets, rebuilt.targets)
                    stream.acknowledge(item.task_id, used_for_training=False)
            assert stream.state_dict()["trained"] == 0
        assert g.run_generation(request, folder / "saved").attempted == 0
        records.append(
            dict(
                name=name,
                inventory_id=inventory,
                slope=slope,
                offset=offset,
                max_absolute_error=max(errors),
                tasks=result.completed,
                saved_online_replay="PASS",
                resumed_new_tasks=0,
                trained=0,
            )
        )
    original = cases()[1][2]
    try:
        replace(
            original,
            nodes=(
                replace(original.nodes[0], parents=(2,), weights=((1.0,),)),
                *original.nodes[1:],
            ),
        )
    except ValueError:
        cyclic_refused = True
    else:
        raise AssertionError("forward/cyclic graph edit was accepted")
    (out / "report.json").write_text(
        json.dumps(
            dict(
                cases=records,
                cyclic_or_forward_edge_refused=cyclic_refused,
                shared_exogenous_under_edits="NOT_CLAIMED",
                driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
