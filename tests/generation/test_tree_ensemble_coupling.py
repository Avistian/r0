"""Common-stream coupling is explicit, replayable and independent of weight draws."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.requests import record_matches
from r0.modules.generation.lib.tree_ensemble_construction import construct_tree_ensemble


def controls(probability: float | None) -> dict[str, Any]:
    doc = json.loads(Path("configs/generation/sampled-tree-ensemble-cpu.json").read_text())
    result = json.loads(doc["construction"]["controls_json"])
    result["members"] = [result["members"][0]] * 4
    result["weights"] = []
    if probability is not None:
        result["coupling"] = {"probability": probability, "version": "r0-common-stream-v1"}
    return result


@pytest.mark.parametrize("probability", [0.0, 0.5, 1.0])
def test_coupling_matches_independent_rng_oracle(probability: float) -> None:
    construction = g.GraphConstruction(json.dumps(controls(probability)), 42)
    recipe, receipt = construct_tree_ensemble(
        construction, limits=p.CausalLimits(), seed=29, task_id=5
    )
    uniform = np.random.default_rng(np.random.SeedSequence([0x434F5550, 42, 29, 5])).random(4)
    expected = (uniform < probability).tolist()
    assert receipt["coupling"]["shared"] == expected
    for index, member in enumerate(receipt["members"]):
        namespace = [0x53484152, 42, 29, 5] if expected[index] else [0x454E534D, 42, 29, 5, index]
        request = p.tree_extension_request_from_dict(member["request"])
        drawn = p.sample_tree_extension(
            request, rng=np.random.default_rng(np.random.SeedSequence(namespace))
        )
        assert json.loads(json.dumps(asdict(drawn))) == member
    if probability == 1:
        assert all(m == receipt["members"][0] for m in receipt["members"])
    if probability == 0:
        old, old_receipt = construct_tree_ensemble(
            g.GraphConstruction(json.dumps(controls(None)), 42),
            limits=p.CausalLimits(),
            seed=29,
            task_id=5,
        )
        assert asdict(old) == asdict(recipe)
        assert old_receipt["members"] == receipt["members"]


def test_coupled_shard_save_reload_resume(tmp_path: Path) -> None:
    request = g.request_from_dict(
        {
            "construction": asdict(g.GraphConstruction(json.dumps(controls(0.5)), 42)),
            "seed": 29,
            "count": 2,
            "max_seconds": 60,
            "max_bytes": 16000000,
        }
    )
    first = g.run_guarded(request, tmp_path)
    assert first.returncode == 0, first.stderr
    saved = [t for archive in tmp_path.rglob("data-*.zip") for t in g.load_group(archive)]
    assert len(saved) == 2
    assert all("coupling" in json.loads(t.recipe_json)["construction"] for t in saved)
    record = json.loads(saved[0].recipe_json)
    record["construction"]["coupling"]["shared"][0] = not record["construction"]["coupling"][
        "shared"
    ][0]
    assert not record_matches(record, request, record["task_id"])
    resumed = g.run_guarded(request, tmp_path)
    assert resumed.returncode == 0, resumed.stderr
    assert resumed.summary is not None
    assert resumed.summary["generated"] == 0


def test_coupling_does_not_change_size_selection_or_weight_streams() -> None:
    independent = controls(None)
    independent["prior"] = asdict(
        g.TreeEnsemblePrior(min_members=2, max_members=4, weight_law="dirichlet")
    )
    coupled = {**independent, "coupling": asdict(g.TreeEnsembleCoupling(1))}
    receipts = [
        construct_tree_ensemble(
            g.GraphConstruction(json.dumps(c), 42), limits=p.CausalLimits(), seed=29, task_id=5
        )[1]
        for c in (independent, coupled)
    ]
    assert receipts[0]["selected_templates"] == receipts[1]["selected_templates"]
    assert receipts[0]["weights"] == receipts[1]["weights"]
    assert all(m == receipts[1]["members"][0] for m in receipts[1]["members"])
    for invalid in (-0.1, 1.1, float("nan"), True):
        with pytest.raises(ValueError, match="probability"):
            g.TreeEnsembleCoupling(invalid)
