"""Fresh population-fit admission and actual mixed-campaign identity custody."""

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest

from r0.modules import generation as g
from r0.modules import priors as p


def request(sampled: bool, population: str) -> g.RunRequest:
    filename = (
        "sampled-population-forest-cpu.json" if sampled else "population-forest-resampling-cpu.json"
    )
    raw = json.loads((Path("configs/generation") / filename).read_text())
    controls = json.loads(raw["construction"]["controls_json"])
    controls["population"] = population
    controls["mixed"] = (
        asdict(p.MixedFitPopulation()) if population == "mixed-independent" else None
    )
    entry = controls["fits"][0]
    plan = entry["prior"]["base"] if sampled else entry["plan"]
    if sampled:
        entry["prior"]["population"] = population
    if population != "mixed-independent":
        plan.pop("rows")
    raw["construction"]["controls_json"] = json.dumps(controls)
    raw["count"] = 1
    return g.request_from_dict(raw)


@pytest.mark.parametrize("sampled", [False, True])
@pytest.mark.parametrize(
    "population", ["support-only", "batch-refit-reference", "mixed-independent"]
)
def test_population_fit_is_admitted_without_constructing_backend(
    sampled: bool, population: str, monkeypatch: pytest.MonkeyPatch
):
    def fail(*args: Any, **kwargs: Any):
        raise AssertionError("planning cannot fit")

    monkeypatch.setattr("r0.modules.priors.lib.fitted_population_fit.fit_backend", fail)
    plan = g.CoveragePlan(
        (g.CoverageStratum("population", request(sampled, population)),), total=100_000_000
    )
    assert g.coverage_plan_from_json(plan.to_json()) == plan
    assert g.coverage_allocations(plan)[0].count == 100_000_000


def altered(source: g.RunRequest, controls: dict[str, Any]) -> g.RunRequest:
    assert source.construction is not None
    return replace(
        source, construction=g.GraphConstruction(json.dumps(controls), source.construction.seed)
    )


@pytest.mark.parametrize("sampled", [False, True])
def test_unreachable_fit_does_not_establish_fresh_source(sampled: bool):
    source = request(sampled, "support-only")
    assert source.construction is not None
    controls = json.loads(source.construction.controls_json)
    skeleton = controls["skeleton"]
    skeleton["nodes"].append(skeleton["nodes"][1])
    skeleton["target"] = [[2, 0]]
    source = altered(source, controls)
    with pytest.raises(ValueError, match="independent-source"):
        g.CoveragePlan((g.CoverageStratum("unused", source),), total=2)
    assert not g.CoveragePlan(
        (g.CoverageStratum("unused", source),), total=2, require_fresh=False
    ).require_fresh


@pytest.mark.parametrize(("probability", "cap"), [(1.0, 100), (0.5, 1)])
def test_deterministic_single_class_mixed_targets_do_not_count_as_fresh(
    probability: float, cap: int
):
    source = request(False, "mixed-independent")
    assert source.construction is not None
    controls = json.loads(source.construction.controls_json)
    controls["fits"][0]["plan"]["task"] = "classification"
    controls["mixed"].update(
        target_cardinality="geometric", geometric_probability=probability, maximum_cardinality=cap
    )
    with pytest.raises(ValueError, match="independent-source"):
        g.CoveragePlan((g.CoverageStratum("constant-target", altered(source, controls)),), total=2)


def test_reachable_upstream_fit_counts_even_when_not_direct_readout():
    source = request(True, "support-only")
    assert source.construction is not None
    controls = json.loads(source.construction.controls_json)
    node = dict(controls["skeleton"]["nodes"][1])
    node["parents"] = [1]
    controls["skeleton"]["nodes"].append(node)
    controls["skeleton"]["target"] = [[2, 0]]
    assert g.CoveragePlan(
        (g.CoverageStratum("ancestor", altered(source, controls)),), total=2
    ).require_fresh


def test_mixed_campaign_actual_functions_quotas_and_resume(tmp_path: Path):
    plan = g.coverage_plan_from_json(
        Path("configs/generation/mlp-population-forest-mixture-cpu.json").read_text()
    )
    planned = g.planned_coverage(plan)
    assert planned["marginals"]["family"] == {"mlp": 14, "forest": 6}
    forests: dict[str, list[dict[str, Any]]] = {}
    networks: list[str] = []
    for index in range(planned["shards"]):
        shard = g.coverage_shard(plan, index)
        result = g.run_coverage_shard(plan, index, tmp_path)
        assert result.returncode == 0, result.stderr
        assert result.summary is not None
        assert result.summary["generated"] == shard.request.count
        for archive in (tmp_path / "shards" / f"{index:08d}").rglob("data-*.zip"):
            for task in g.load_group(archive):
                recipe = json.loads(task.recipe_json)["recipe"]
                if shard.stratum == "mlp":
                    networks.append(json.dumps(recipe["network"]["function"], sort_keys=True))
                else:
                    fit = recipe["fits"][0]["realization"]
                    assert (
                        fit["population"]
                        == dict(next(s.tags for s in plan.strata if s.key == shard.stratum))[
                            "population"
                        ]
                    )
                    forests.setdefault(shard.stratum, []).append(fit)
        before = {
            p: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.rglob("data-*.zip")
        }
        repeat = g.run_coverage_shard(plan, index, tmp_path)
        assert repeat.returncode == 0, repeat.stderr
        assert repeat.summary is not None
        assert repeat.summary["generated"] == 0
        assert before == {
            p: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.rglob("data-*.zip")
        }
    assert len(networks) == len(set(networks)) == 14
    for fits in forests.values():
        assert len(fits) == 2
        assert fits[0]["function"] != fits[1]["function"]
        assert fits[0]["inputs"] != fits[1]["inputs"]
    assert len(forests) == 3
    inspected = g.inspect_coverage(plan, tmp_path)
    assert inspected["status"] == "COMPLETE"
    assert inspected["totals"]["committed"] == 20
    assert inspected["totals"]["failed_unresolved"] == 0
    assert inspected["committed_tag_marginals"] == planned["marginals"]
