"""Committed rejected candidates cannot satisfy an accepted-dataset target."""

import json
from dataclasses import asdict
from pathlib import Path

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.tabicl_source_construction import source_planning_task


def request(classification: bool) -> g.RunRequest:
    limits = p.CausalLimits(working_bytes=1024**3)
    source = p.TabICLSourceRequest(
        p.TabICLAddressing(0, 7, 3, 2),
        p.TabICLShapeOptions(
            min_features=2,
            max_features=4,
            min_seq_len=None,
            max_seq_len=16,
            min_train_size=1,
            max_train_size=2,
        ),
        max_classes=2 if classification else 0,
        limits=limits,
    )
    retry = p.TabICLRetryRequest(source, max_attempts=1)
    task = source_planning_task()
    controls = {
        "topology": "tabicl-retried-source",
        "version": "tabicl-retry-construction-r0-v1",
        "task": asdict(task),
        "request": asdict(retry),
    }
    return g.RunRequest(
        task,
        seed=33,
        count=1,
        max_seconds=180,
        max_bytes=32_000_000,
        construction=g.GraphConstruction(json.dumps(controls), 0),
        causal_limits=limits,
    )


def test_accepted_and_exhausted_saved_artifacts_have_distinct_denominators(tmp_path: Path):
    plan = g.CoveragePlan(
        (
            g.CoverageStratum("accepted", request(False), tags=(("fixture", "regression"),)),
            g.CoverageStratum("exhausted", request(True), tags=(("fixture", "classification"),)),
        ),
        total=2,
        shard_size=1,
    )
    for index in range(2):
        result = g.run_coverage_shard(plan, index, tmp_path)
        assert result.returncode == 0, result.stderr
    report = g.inspect_coverage(plan, tmp_path)
    assert report["totals"]["committed"] == 2
    assert report["accepted_by_source"] == 1
    assert report["exhausted_by_source"] == 1
    assert report["source_acceptance_unassessed"] == 0
    assert report["source_attempts"] == 2
    assert report["source_rejected_attempts"] == 1
    assert report["accepted_target_remaining"] == 1
    assert report["source_acceptance_status"] == "UNPROVEN"
    assert report["accepted_by_source_tag_marginals"] == {
        "fixture": {"regression": 1, "classification": 0}
    }
    assert report["committed_tag_marginals"] == {"fixture": {"regression": 1, "classification": 1}}
    # Resume preserves candidate evidence and does not increment either denominator.
    for index in range(2):
        assert g.run_coverage_shard(plan, index, tmp_path).returncode == 0
    assert g.inspect_coverage(plan, tmp_path) == report


def test_existing_recipes_are_unassessed_not_automatically_accepted(tmp_path: Path):
    run = g.RunRequest(
        p.LinearRecipe(rows=16, context_rows=8),
        seed=0,
        count=1,
        max_seconds=30,
        max_bytes=8_000_000,
        sampling=g.RecipeSampling("polynomial"),
    )
    plan = g.CoveragePlan((g.CoverageStratum("legacy", run),), total=1)
    before = g.inspect_coverage_shard(plan, 0, tmp_path)
    assert before["accepted_by_source"] == 0
    assert before["accepted_target_remaining"] == 1
    assert g.run_coverage_shard(plan, 0, tmp_path).returncode == 0
    after = g.inspect_coverage(plan, tmp_path)
    assert after["totals"]["committed"] == 1
    assert after["accepted_by_source"] == 0
    assert after["source_acceptance_unassessed"] == 1
    assert after["source_acceptance_status"] == "UNPROVEN"
