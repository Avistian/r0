"""Independent proxy/update oracles and actual source-bound pilot integration."""

import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.adaptive_coverage import AdaptiveCoveragePolicy
from r0.modules.generation.lib.adaptive_signals import (
    AdaptiveSignalPolicy,
    adaptive_signals_from_json,
    advance_adaptive_signals,
    replay_adaptive_signals,
    verify_adaptive_signals,
)
from r0.modules.generation.lib.measured_feedback import (
    COST_BASIS,
    canonical,
    collect_synthetic_feedback,
    run_measured_coverage_pilot,
    verify_synthetic_feedback,
)
from r0.modules.generation.lib.synthetic_probes import SyntheticProbeProtocol, probe_context


def policy(total: int = 100) -> AdaptiveSignalPolicy:
    request = g.RunRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1),
        seed=5,
        count=1,
        group_size=1,
        max_seconds=30,
        max_bytes=8_000_000,
        sampling=g.RecipeSampling("polynomial"),
    )
    controls = AdaptiveCoveragePolicy(
        g.CoveragePlan(tuple(g.CoverageStratum(k, request) for k in ("a", "b")), total),
        exploration_ppm=200_000,
        smoothing_ppm=500_000,
        max_step_ppm=100_000,
    )
    return AdaptiveSignalPolicy(
        controls, coverage_weight=0, difficulty_weight=1, measured_cost=True
    )


def feedback(plan: g.CoveragePlan) -> dict[str, Any]:
    return {
        "version": "synthetic-feedback-v1",
        "plan_id": plan.identity,
        "tree_sha256": "a" * 64,
        "measurement_sha256": "b" * 64,
        "cost_basis": COST_BASIS,
        "strata": [
            {
                "key": s.key,
                "attempted": s.minimum,
                "committed": s.minimum,
                "failed": 0,
                "accepted_by_source": s.minimum,
                "exhausted_by_source": 0,
                "source_acceptance_unassessed": 0,
                "probe_available": s.minimum,
                "difficulty_ppm": 750_000 if s.key == "a" else 250_000,
                "complementarity_ppm": 0,
                "cost_ns": (2 if s.key == "a" else 1) * s.minimum,
                "cost_denominator": s.minimum,
            }
            for s in plan.strata
        ],
    }


def toy() -> p.TrainingTask:
    # Train x=-3,-1,1,3 with labels 0,0,0,1. Centroids -1 and 3
    # choose class1 at heldout x=2,3. The median stump ties right -> class0.
    # Heldout labels 0,1,0,1: each probe makes two different errors, union none.
    return p.TrainingTask(
        source_task_id="toy",
        episode_id="toy",
        task_type="binary",
        recipe_json="{}",
        mechanism_json="{}",
        inputs=torch.tensor(
            [[-3.0], [2.0], [-1.0], [3.0], [1.0], [2.0], [3.0], [3.0], [50.0], [60.0]]
        ),
        targets=torch.tensor([0, 0, 0, 1, 0, 0, 1, 1, 0, 1]),
        scores=torch.zeros(10),
        probabilities=None,
        context_indices=torch.arange(8),
        query_indices=torch.tensor([8, 9]),
        classes=("0", "1"),
    )


def test_literal_context_proxy_and_query_mutation_oracle() -> None:
    task = toy()
    result = probe_context(task)
    assert result["predictions"]["linear"] == [1, 1, 1, 1]
    assert result["predictions"]["stump"] == [0, 0, 0, 0]
    assert result["losses"]["linear"] == [1, 0, 1, 0]
    assert result["losses"]["stump"] == [0, 1, 0, 1]
    assert result["difficulty_ppm"] == result["complementarity_ppm"] == 500_000
    assert result["union_loss"] == 0
    assert result["descriptors"]["largest_class_share"] == 5 / 8
    mutated = task.targets.clone()
    mutated[task.query_indices] = 1000
    inputs = task.inputs.clone()
    inputs[task.query_indices] = -1e8
    changed = replace(task, targets=mutated, inputs=inputs, scores=torch.full((10,), 99.0))
    assert probe_context(changed) == result
    # Context holdout labels change the score, never probe fitting/predictions.
    mutated[torch.tensor([1, 3, 5, 7])] = 1
    altered = probe_context(replace(task, targets=mutated))
    assert altered["predictions"] == result["predictions"]
    assert altered["difficulty_ppm"] == 0


def test_unavailable_and_context_preprocessing_bounds() -> None:
    assert (
        probe_context(replace(toy(), context_indices=torch.arange(3)))["reason"]
        == "context_too_small_or_feature_limit"
    )
    assert probe_context(toy(), SyntheticProbeProtocol(max_rows=4))["context_rows"] == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="invalid bounded"):
        SyntheticProbeProtocol(max_rows=True)
    # Regression remains bounded and does not read query targets.
    task = replace(toy(), task_type="regression", targets=toy().targets.float(), classes=())
    report = probe_context(task)
    assert report["status"] == "available"
    assert 0 <= report["difficulty_ppm"] <= 1_000_000


def test_literal_weight_cost_exploration_smoothing_oracle() -> None:
    request = policy()
    state = replay_adaptive_signals(request)
    updated = replay_adaptive_signals(request, (canonical(feedback(state.plan)),))
    # Difficulty3:1 / cost2:1 -> 3:2; exploration20% -> .58:.42;
    # smoothing50% from .5 -> .54:.46. Minimum1 + residual98 -> 54:46.
    assert updated.probabilities == (("1/2", "1/2"), ("27/50", "23/50"))
    assert [s.minimum for s in updated.plan.strata] == [54, 46]
    assert updated.plan.start == 100
    assert adaptive_signals_from_json(updated.to_json()) == updated
    capped = replace(request, controls=replace(request.controls, max_step_ppm=10_000))
    assert replay_adaptive_signals(capped, (canonical(feedback(state.plan)),)).probabilities[
        -1
    ] == ("51/100", "49/100")


@pytest.mark.parametrize(
    "mutation", ["plan", "hash", "counts", "missing", "cost", "bool", "duplicate"]
)
def test_feedback_adversarial_inputs(mutation: str) -> None:
    request = policy()
    state = replay_adaptive_signals(request)
    value = feedback(state.plan)
    row = value["strata"][0]
    if mutation == "plan":
        value["plan_id"] = "x" * 64
    if mutation == "hash":
        value["tree_sha256"] = "x" * 64
    if mutation == "counts":
        row["accepted_by_source"] = 0
    if mutation == "missing":
        row.update(difficulty_ppm=None, complementarity_ppm=None, probe_available=0)
    if mutation == "cost":
        row["cost_denominator"] = 0
    if mutation == "bool":
        row["difficulty_ppm"] = True
    if mutation == "duplicate":
        value["strata"][1]["key"] = "a"
    with pytest.raises(ValueError, match="feedback|adaptive"):
        replay_adaptive_signals(request, (canonical(value),))


def test_coverage_basis_does_not_promote_unassessed_or_exhausted() -> None:
    request = replace(policy(), coverage_weight=1, difficulty_weight=0, measured_cost=False)
    state = replay_adaptive_signals(request)
    value = feedback(state.plan)
    value["strata"][0].update(accepted_by_source=0, source_acceptance_unassessed=50)
    accepted = replay_adaptive_signals(request, (canonical(value),))
    committed = replay_adaptive_signals(
        replace(request, coverage_basis="committed"), (canonical(value),)
    )
    assert accepted.cumulative_coverage == (("a", 0), ("b", 50))
    assert committed.cumulative_coverage == (("a", 50), ("b", 50))
    assert accepted.probabilities[-1] == ("3/5", "2/5")
    assert committed.probabilities[-1] == ("1/2", "1/2")


def test_actual_measured_pilot_custody_and_adaptive_round(tmp_path: Path) -> None:
    request = policy(2)
    state = replay_adaptive_signals(request)
    out, receipt_path = tmp_path / "source", tmp_path / "measurement.json"
    receipt = run_measured_coverage_pilot(state.plan, out, receipt_path)
    assert receipt["status"] == "terminal", receipt
    data = collect_synthetic_feedback(state.plan, out, receipt_path)
    assert all(row["cost_ns"] > 0 and row["cost_denominator"] == 1 for row in data["strata"])
    assert all(row["source_acceptance_unassessed"] == 1 for row in data["strata"])
    assert all(row["probe_available"] == 1 for row in data["strata"])
    verify_synthetic_feedback(data, state.plan, out, receipt_path)
    updated = advance_adaptive_signals(state, out, receipt_path)
    verify_adaptive_signals(updated, ((out, receipt_path),))
    assert sum(map(Fraction, updated.probabilities[-1])) == 1
    with pytest.raises(ValueError, match="fresh"):
        run_measured_coverage_pilot(state.plan, out, tmp_path / "other.json")
    tampered = json.loads(canonical(data))
    tampered["strata"][0]["difficulty_ppm"] += 1
    with pytest.raises(ValueError, match="differs"):
        verify_synthetic_feedback(tampered, state.plan, out, receipt_path)
    (tmp_path / "feedback.json").write_text(canonical(data))
    (tmp_path / "adaptive-state.json").write_text(updated.to_json())
    original = canonical(receipt)
    receipt["measurements"][0]["request_id"] = "0" * 64
    receipt_path.write_text(canonical(receipt))
    with pytest.raises(ValueError, match="mismatch"):
        collect_synthetic_feedback(state.plan, out, receipt_path)
    receipt_path.write_text(original)
    extra = out / "unexpected.txt"
    extra.write_text("source mutation")
    with pytest.raises(ValueError, match="sealed coverage contents changed"):
        collect_synthetic_feedback(state.plan, out, receipt_path)
    extra.unlink()


def test_interrupted_and_timeout_receipts_remain_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from r0.modules.generation.lib import measured_feedback as module
    from r0.modules.generation.lib.job import JobResult

    error = MemoryError("injected bounded producer failure")

    def fail(*args: Any, **kwargs: Any) -> Any:
        raise error

    monkeypatch.setattr(module, "run_coverage_shard", fail)
    plan = replay_adaptive_signals(policy(2)).plan
    with pytest.raises(MemoryError, match="injected") as caught:
        run_measured_coverage_pilot(plan, tmp_path / "interrupted", tmp_path / "interrupted.json")
    assert caught.value is error
    raw = json.loads((tmp_path / "interrupted.json").read_text())
    assert raw["status"] == "interrupted"
    assert raw["measurements"][0]["error_type"] == "MemoryError"
    assert raw["tree_sha256"] is None

    def timeout(*args: Any, **kwargs: Any) -> JobResult:
        return JobResult(-9, True, 1.0, None, "", "killed")

    monkeypatch.setattr(module, "run_coverage_shard", timeout)
    raw = run_measured_coverage_pilot(plan, tmp_path / "timeout", tmp_path / "timeout.json")
    assert raw["status"] == "unavailable"
    assert raw["tree_sha256"] is None
    with pytest.raises(ValueError, match="already sealed"):
        collect_synthetic_feedback(plan, tmp_path / "timeout", tmp_path / "timeout.json")


def test_query_mutation_preserves_policy_decision() -> None:
    request = policy()
    state = replay_adaptive_signals(request)
    before = feedback(state.plan)
    task = toy()
    changed_targets = task.targets.clone()
    changed_targets[task.query_indices] = 777
    after = feedback(state.plan)
    for value, candidate in ((before, task), (after, replace(task, targets=changed_targets))):
        probe = probe_context(candidate)
        value["strata"][0]["difficulty_ppm"] = probe["difficulty_ppm"]
        value["strata"][0]["complementarity_ppm"] = probe["complementarity_ppm"]
    assert (
        replay_adaptive_signals(request, (canonical(before),)).to_json()
        == replay_adaptive_signals(request, (canonical(after),)).to_json()
    )


def test_pilot_limits_and_replay_state_tampering(tmp_path: Path) -> None:
    state = replay_adaptive_signals(policy())
    for plan in (
        replace(
            state.plan,
            total=257,
            strata=tuple(replace(s, minimum=1, weight=1) for s in state.plan.strata),
        ),
        replace(state.plan, shard_size=1),
    ):
        with pytest.raises(ValueError, match="pilots require"):
            run_measured_coverage_pilot(plan, tmp_path / "none", tmp_path / "none.json")
    assert not (tmp_path / "none").exists()
    raw = json.loads(state.to_json())
    raw["probabilities"][0] = ["3/4", "1/4"]
    with pytest.raises(ValueError, match="differs from arithmetic"):
        adaptive_signals_from_json(canonical(raw))


def test_real_source_exhaustion_is_committed_but_not_probe_eligible(tmp_path: Path) -> None:
    template = g.load_request(
        Path(__file__).parents[2] / "configs/generation/tabicl-retried-mlp-cpu.json"
    )
    assert template.construction is not None
    controls = json.loads(template.construction.controls_json)
    controls["request"]["max_attempts"] = 1
    controls["request"]["source"]["max_classes"] = 2
    controls["request"]["source"]["shape_options"].update(
        min_seq_len=None, max_seq_len=16, min_train_size=1, max_train_size=2
    )
    run = replace(
        template,
        count=1,
        start=0,
        construction=replace(template.construction, controls_json=json.dumps(controls)),
    )
    plan = g.CoveragePlan((g.CoverageStratum("exhausted", run),), total=1, start=3)
    out, receipt = tmp_path / "source", tmp_path / "measurement.json"
    assert run_measured_coverage_pilot(plan, out, receipt)["status"] == "terminal"
    data = collect_synthetic_feedback(plan, out, receipt)
    row = data["strata"][0]
    assert row["committed"] == row["exhausted_by_source"] == row["cost_denominator"] == 1
    assert row["accepted_by_source"] == row["probe_available"] == 0
    assert row["difficulty_ppm"] is None
    assert row["tasks"][0]["probe"]["reason"] == "source_exhausted"


def test_terminal_failure_denominator_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Injected local runner outcomes test accounting, not measured performance."""
    from dataclasses import asdict

    from r0.modules.generation.lib import measured_feedback as module
    from r0.modules.generation.lib.job import JobResult
    from r0.modules.generation.lib.runs import run_generation

    def local_failure(plan: g.CoveragePlan, index: int, out: Path, *, workers: int) -> JobResult:
        (out / "coverage-plan.json").write_text(plan.to_json())
        shard = g.coverage_shard(plan, index)

        def fail(task_id: int) -> p.TrainingTask:
            raise ValueError(f"fixture terminal task failure {task_id}")

        summary = run_generation(
            shard.request, out / "shards" / f"{index:08d}", produce=fail, workers=workers
        )
        raw: dict[str, object] = {**asdict(summary), "generated": 0, "device": "cpu"}
        return JobResult(1, False, 0.001, raw, json.dumps(raw), "")

    monkeypatch.setattr(module, "run_coverage_shard", local_failure)
    plan = replay_adaptive_signals(policy(2)).plan
    out, receipt = tmp_path / "source", tmp_path / "measurement.json"
    assert run_measured_coverage_pilot(plan, out, receipt)["status"] == "terminal"
    result = collect_synthetic_feedback(plan, out, receipt)
    for row in result["strata"]:
        assert row["attempted"] == row["failed"] == row["cost_denominator"] == 1
        assert row["committed"] == row["probe_available"] == 0
        assert row["difficulty_ppm"] is None
        assert row["cost_ns"] > 0
