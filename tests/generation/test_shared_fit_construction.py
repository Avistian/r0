"""Public shared fitting survives guarded CLI archives, replay and interruption resume."""

import json
from dataclasses import asdict, replace
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.cli import run
from r0.modules.generation.lib.coverage import fresh_source_request
from r0.modules.generation.lib.requests import record_matches
from r0.modules.priors.lib import shared_fit_backend


def request_document() -> dict[str, Any]:
    return json.loads(Path("configs/generation/shared-fit-population-cpu.json").read_text())


def test_public_shared_fit_cli_archive_resume_and_trace(tmp_path: Path):
    args = [
        "generate",
        "--config",
        "configs/generation/shared-fit-population-cpu.json",
        "--out",
        str(tmp_path),
    ]
    output, errors = StringIO(), StringIO()
    run(args, stdout=output, stderr=errors)
    assert json.loads(output.getvalue())["generated"] == 2, errors.getvalue()
    archives = sorted(tmp_path.rglob("data-*.zip"))
    assert len(archives) == 2
    before = [path.read_bytes() for path in archives]
    tasks = [task for path in archives for task in g.load_group(path)]
    request = g.request_from_dict(request_document())
    identities: list[str] = []
    for task in tasks:
        record = json.loads(task.recipe_json)
        assert record_matches(record, request, record["task_id"])
        graph = p.recipe_from_dict(record["recipe"])
        assert isinstance(graph, p.SharedPopulationGraph)
        identities.append(graph.population.identity)
        assert graph.fits[0].population_identity == graph.fits[1].population_identity
        replay = p.generate_task(graph, seed=record["seed"], task_id=record["task_id"])
        assert torch.equal(replay.inputs, task.inputs)
        assert torch.equal(replay.targets, task.targets)
        trace = p.explain_generation(task, (0, 3))
        assert trace["shared_population_identity"] == graph.population.identity
    assert len(set(identities)) == 2
    output = StringIO()
    run(args, stdout=output, stderr=StringIO())
    assert json.loads(output.getvalue())["generated"] == 0
    assert [path.read_bytes() for path in archives] == before


def test_request_matching_does_not_fit_and_rejects_changed_controls(
    monkeypatch: pytest.MonkeyPatch,
):
    doc = request_document()
    controls = json.loads(doc["construction"]["controls_json"])
    controls["fits"][1]["plan"] = asdict(p.PopulationTreePlan(rows=16))
    doc["construction"]["controls_json"] = json.dumps(controls)
    request = g.request_from_dict(doc)
    assert request.construction is not None
    graph = request.construction.build(p.CausalLimits(), episode_seed=request.seed, task_id=0)
    task = p.generate_task(graph, seed=request.seed, task_id=0)

    def forbidden(*args: object, **kwargs: object):
        raise AssertionError("matching tried to fit an estimator")

    monkeypatch.setattr(shared_fit_backend, "fit_backend", forbidden)
    record = json.loads(task.recipe_json)
    assert record_matches(record, request, 0)
    controls["fits"][0]["plan"]["depth"] = 4
    changed = replace(request, construction=g.GraphConstruction(json.dumps(controls), 42))
    assert not record_matches(record, changed, 0)
    forged = replace(task, targets=task.targets + 1)
    with pytest.raises(ValueError, match="replay"):
        p.explain_generation(forged, (0,))


def test_coverage_qualifies_sampled_pool_but_not_authored_full_table():
    doc = request_document()
    request = g.request_from_dict(doc)
    assert fresh_source_request(request)
    controls = json.loads(doc["construction"]["controls_json"])
    source = p.recipe_from_dict(controls["skeleton"])
    assert isinstance(source, p.FunctionalCausalRecipe)
    pool = p.SharedFitPopulation(
        p.PopulationTreePlan(rows=16),
        tuple((float(i),) for i in range(16)),
        tuple((float(i * i),) for i in range(16)),
        (0,),
        p.shared_fit_parent_identity(source, 1),
        "authored finite fixture",
    )
    controls["population"] = {"kind": "authored", "record": asdict(pool)}
    controls["resampling"] = {"kind": "fixed", "mode": "full", "rows": 16}
    controls["fits"] = [
        {"node": i, "plan": asdict(p.PopulationTreePlan(rows=16, splitter="best"))} for i in (1, 2)
    ]
    doc["construction"]["controls_json"] = json.dumps(controls)
    assert not fresh_source_request(g.request_from_dict(doc))
