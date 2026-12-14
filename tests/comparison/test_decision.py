"""Offline #367 decisions from synthetic public CLI records."""

import hashlib
import json
import runpy
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOC = dict[str, Any]


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def receipt(root: Path, name: str, data: DOC) -> DOC:
    path = root / name
    raw = json.dumps(data)
    path.write_text(raw)
    return dict(receipt=name, receipt_sha256=digest(raw))


def update_cost(root: Path, entry: DOC, **changes: Any) -> None:
    name = entry["receipt"]
    payload = json.loads((root / name).read_text())
    payload.update(changes)
    entry.update(receipt(root, name, payload))


def packet(root: Path) -> DOC:
    return {
        "probe": receipt(
            root,
            "probe.json",
            {
                "status": "MEASURED",
                "rows": 4096,
                "context_rows": 3072,
                "max_features": 512,
                "batch_datasets": 4,
                "updates": 200,
                "seconds": 200,
                "observed_usd": 1,
                "usd_per_hour": 3.6,
                "extra_usd_per_run": 0.5,
                "rate_source": "test fixture",
            },
        ),
        "draws": {
            "native": 1200,
            "history": 2400,
            "nine-wide": 1200,
            "equal-weight": 1152,
        },
    }


def decide(root: Path, doc: DOC, monkeypatch: pytest.MonkeyPatch, *, fixture: bool = True) -> DOC:
    path, out = root / "packet.json", root / "report.json"
    path.write_text(json.dumps(doc))
    out.unlink(missing_ok=True)
    cli = ROOT / "scripts/mixture367/decide.py"
    monkeypatch.setattr(sys, "path", [str(cli.parent), *sys.path])
    args = [str(cli), str(path), "--out", str(out)]
    if fixture:
        args.append("--fixture")
    monkeypatch.setattr(sys, "argv", args)
    exit_code = 0
    try:
        runpy.run_path(str(cli), run_name="__main__")
    except SystemExit as error:
        exit_code = error.code
    result = json.loads(out.read_text())
    assert exit_code == (2 if result["status"] == "INVALID" else 0)
    if fixture and not exit_code:
        assert result["status"] == "FIXTURE_ONLY"
        assert "winner" not in result
        return dict(result["simulation"], launch_authorized=False)
    return result


def test_probe_prices_all_four_without_authorizing_spend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    doc = packet(tmp_path)
    result = decide(tmp_path, doc, monkeypatch)
    assert result["status"] == "PRICED"
    assert result["launch_authorized"] is False
    assert result["tables_per_second"] == 4
    assert result["estimated_screen_with_probe_usd"] == 13
    update_cost(tmp_path, doc["probe"], seconds=300)
    assert decide(tmp_path, doc, monkeypatch)["reason"] == "REPRICE_SLOW_PROBE"
    update_cost(tmp_path, doc["probe"], seconds=200, usd_per_hour=25)
    assert decide(tmp_path, doc, monkeypatch)["reason"] == "SCREEN_OVER_BUDGET"
    update_cost(tmp_path, doc["probe"], status="ESTIMATED")
    assert decide(tmp_path, doc, monkeypatch)["status"] == "INVALID"


def run_record(
    root: Path,
    arm: str,
    scores: tuple[float, ...],
    seed: int = 36701,
) -> DOC:
    import csv
    from dataclasses import asdict
    from decimal import Decimal
    from statistics import fmean

    from r0.modules.model import LearnerConfig

    panel = ROOT / "docs/verification/issue366/search/robust/tabarena.csv"
    tasks = ("binary", "multiclass", "regression")
    skill: dict[str, float] = dict(zip(tasks, scores, strict=True))
    records: list[DOC] = []
    for row in csv.DictReader(panel.read_text().splitlines()):
        spec = {k: int(v) for k, v in row.items()}
        if spec["predictors"] > 256:
            continue
        rows = spec["rows"]
        count = 4096 if rows >= 4096 else min(rows, 2560)
        context = 3072 if count == 4096 else count * 3 // 5
        task = {2: "binary", 0: "regression"}.get(spec["classes"], "multiclass")
        records.append(
            dict(
                **spec,
                task=task,
                context=context,
                queries=count - context,
                metric="rmse" if task == "regression" else "brier",
                missing=False,
                source_sha256=digest(row["did"]),
                split_sha256=digest("s" + row["did"]),
                simple=1.0,
                boosted_tree=0.0,
                r0=float(1 - Decimal(str(skill[task]))),
                skill=skill[task],
                status="SCORED",
            )
        )
    run_id = f"{arm}-{seed}"
    payload = dict(
        version="tabarena-v0.1-dev-367-v1",
        descriptors_sha256=digest(panel.read_text()),
        step=2500,
        tasks=10000,
        examples=10240000,
        training_seed=seed,
        seed=367,
        training_config=dict(
            seed=seed,
            learning_rate=0.001,
            learning_rate_schedule="linear-cooldown",
            clip_norm=1.0,
            weight_decay=0.01,
            max_steps=2500,
        ),
        model=asdict(LearnerConfig.a100(scale="small", max_features=512)),
        run_id=run_id,
        checkpoint_sha256=digest(run_id),
        weights_sha256=digest("w" + run_id),
        target="target",
        device="cpu",
        status="SCORED",
        refusals=[],
        primary=fmean(scores),
        slices={
            t: dict(mean_skill=skill[t], count=sum(r["task"] == t for r in records)) for t in tasks
        },
        datasets=records,
    )
    path = root / f"{run_id}.json"
    path.write_text(json.dumps(payload))
    return dict(
        evaluation=path.name,
        evaluation_sha256=digest(path.read_text()),
        **receipt(
            root,
            run_id + "-cost.json",
            dict(status="MEASURED", run_id=run_id, arm=arm, observed_usd=2),
        ),
    )


def screen(root: Path) -> DOC:
    doc = packet(root)
    doc["S1"] = {arm: run_record(root, arm, (0.5, 0.5, 0.5)) for arm in doc["draws"]}
    return doc


def test_one_vote_per_task_and_inclusive_slice_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    doc = screen(tmp_path)
    assert decide(tmp_path, doc, monkeypatch)["reason"] == "KEEP_NATIVE"
    doc["S1"]["history"] = run_record(tmp_path, "history", (0.48, 0.54, 0.54))
    result = decide(tmp_path, doc, monkeypatch)
    assert result["status"] == "SELECTED"
    assert result["winner"] == "history"
    assert result["S1"]["history"]["primary"] == pytest.approx(0.52)
    assert result["observed_screen_with_probe_usd"] == 9
    doc["S1"]["history"] = run_record(tmp_path, "history", (0.479, 0.6, 0.6))
    assert decide(tmp_path, doc, monkeypatch)["reason"] == "KEEP_NATIVE"


def approve(doc: DOC, result: DOC) -> None:
    doc["s2_approval"] = dict(
        by="Piotr",
        reference="synthetic fixture only",
        screen_sha256=result["screen_sha256"],
        ceiling_usd=10,
    )


def test_every_arm_at_the_boundary_needs_second_approval_and_distinct_seed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc = screen(tmp_path)
    doc["S1"]["history"] = run_record(tmp_path, "history", (0.51,) * 3)
    result = decide(tmp_path, doc, monkeypatch)
    assert result["status"] == "HOLD"
    assert result["reason"] == "S2_NEEDS_SECOND_OK"
    assert result["s2_required"] == sorted(doc["draws"])
    assert result["estimated_s2_usd"] == 12
    approve(doc, result)
    assert decide(tmp_path, doc, monkeypatch)["reason"] == "S2_OVER_BUDGET"
    doc["s2_approval"]["ceiling_usd"] = 20
    assert decide(tmp_path, doc, monkeypatch)["reason"] == "S2_RESULTS_REQUIRED"
    doc["S2"] = {a: run_record(tmp_path, a, (0.5,) * 3, 36702) for a in doc["draws"]}
    doc["S2"]["history"] = run_record(tmp_path, "history", (0.55,) * 3, 36702)
    assert decide(tmp_path, doc, monkeypatch)["winner"] == "history"
    del doc["S2"]["equal-weight"]
    assert decide(tmp_path, doc, monkeypatch)["status"] == "INVALID"


def test_second_seed_mean_then_draws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    doc = screen(tmp_path)
    for name, value in (("history", 0.6), ("nine-wide", 0.59)):
        doc["S1"][name] = run_record(tmp_path, name, (value,) * 3)
    result = decide(tmp_path, doc, monkeypatch)
    assert result["s2_required"] == ["history", "nine-wide"]
    doc["S2"] = {a: run_record(tmp_path, a, (0.6,) * 3, 36702) for a in result["s2_required"]}
    assert decide(tmp_path, doc, monkeypatch)["reason"] == "S2_NEEDS_SECOND_OK"
    approve(doc, result)
    tied = decide(tmp_path, doc, monkeypatch)
    assert tied["winner"] == "nine-wide"
    doc["S2"]["history"] = run_record(tmp_path, "history", (0.65,) * 3, 36702)
    result = decide(tmp_path, doc, monkeypatch)
    assert result["winner"] == "history"
    assert result["means"]["history"] == 0.625
    update_cost(tmp_path, doc["S2"]["history"], observed_usd=9)
    assert decide(tmp_path, doc, monkeypatch)["reason"] == "S2_OVER_BUDGET"


def rewrite(root: Path, entry: DOC, payload: DOC) -> None:
    raw = json.dumps(payload)
    (root / entry["evaluation"]).write_text(raw)
    entry["evaluation_sha256"] = digest(raw)


@pytest.mark.parametrize(
    "change",
    [
        "split",
        "baseline",
        "score",
        "short",
        "missing",
        "seed",
        "learner",
        "tasks",
        "stale",
        "reused",
    ],
)
def test_incomparable_or_altered_scores_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    doc = screen(tmp_path)
    entry = doc["S1"]["native"]
    payload = json.loads((tmp_path / entry["evaluation"]).read_text())
    row = payload["datasets"][0]
    if change == "split":
        row["split_sha256"] = digest("another")
    elif change == "baseline":
        row.update(simple=0.8, r0=0.4)
    elif change == "score":
        payload["primary"] = 0.9
    elif change == "short":
        payload["step"] = 1250
    elif change == "missing":
        payload["datasets"].pop()
    elif change == "seed":
        payload["training_config"]["seed"] = payload["training_seed"] = 18
    elif change == "learner":
        payload["model"]["max_features"] = 256
    elif change == "tasks":
        payload["examples"] -= 1
    elif change == "reused":
        doc["S1"]["history"] = entry
    rewrite(tmp_path, entry, payload)
    if change == "stale":
        entry["evaluation_sha256"] = digest("changed")
    assert decide(tmp_path, doc, monkeypatch)["status"] == "INVALID"


def test_invalid_denominators_excluded_consistently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    doc = screen(tmp_path)
    before = decide(tmp_path, doc, monkeypatch)
    for entry in doc["S1"].values():
        payload = json.loads((tmp_path / entry["evaluation"]).read_text())
        row = payload["datasets"][0]
        row.update(boosted_tree=1.0, status="NONPOSITIVE_DENOMINATOR", skill=None)
        payload["slices"][row["task"]]["count"] -= 1
        rewrite(tmp_path, entry, payload)
    result = decide(tmp_path, doc, monkeypatch)
    assert result["reason"] == "KEEP_NATIVE"
    assert result["scored_counts"]["binary"] == before["scored_counts"]["binary"] - 1


def test_four_funded_arms_required(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    doc = screen(tmp_path)
    update_cost(tmp_path, doc["S1"]["native"], observed_usd=58)
    assert decide(tmp_path, doc, monkeypatch)["reason"] == "KEEP_NATIVE"
    update_cost(tmp_path, doc["S1"]["native"], observed_usd=58.01)
    assert decide(tmp_path, doc, monkeypatch)["reason"] == "SCREEN_OVER_BUDGET"
    del doc["S1"]["native"]["receipt"]
    assert decide(tmp_path, doc, monkeypatch)["status"] == "INVALID"
    del doc["S1"]["native"]
    assert decide(tmp_path, doc, monkeypatch)["status"] == "INVALID"


def test_measured_cost_receipt_must_be_present_and_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc = screen(tmp_path)
    doc["S1"]["history"]["receipt_sha256"] = digest("unmatched")
    assert decide(tmp_path, doc, monkeypatch)["status"] == "INVALID"
    doc = screen(tmp_path)
    doc["probe"]["receipt_sha256"] = digest("unmatched")
    assert decide(tmp_path, doc, monkeypatch)["status"] == "INVALID"


def test_s2_cannot_reuse_a_seed_or_cherry_pick_screening_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc = screen(tmp_path)
    for name in ("history", "nine-wide"):
        doc["S1"][name] = run_record(tmp_path, name, (0.6,) * 3)
    result = decide(tmp_path, doc, monkeypatch)
    approve(doc, result)
    doc["S2"] = {a: run_record(tmp_path, a, (0.6,) * 3, 36702) for a in result["s2_required"]}
    update_cost(tmp_path, doc["S1"]["native"], observed_usd=2.5)
    assert decide(tmp_path, doc, monkeypatch)["status"] == "INVALID"
    update_cost(tmp_path, doc["S1"]["native"], observed_usd=2)
    for entry in doc["S2"].values():
        payload = json.loads((tmp_path / entry["evaluation"]).read_text())
        payload["training_config"]["seed"] = payload["training_seed"] = 36701
        rewrite(tmp_path, entry, payload)
    assert decide(tmp_path, doc, monkeypatch)["status"] == "INVALID"


def test_ineligible_leader_outside_eligible_band_requires_review(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc = screen(tmp_path)
    doc["S1"]["history"] = run_record(tmp_path, "history", (0.46, 0.75, 0.75))
    doc["S1"]["nine-wide"] = run_record(tmp_path, "nine-wide", (0.55,) * 3)
    result = decide(tmp_path, doc, monkeypatch)
    assert result["status"] == "HOLD"
    assert result["eligible"] == ["nine-wide"]
    assert result["reason"] == "INELIGIBLE_LEADER_REVIEW"


def test_malformed_tie_panel_is_invalid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc = screen(tmp_path)
    doc["S1"]["history"] = run_record(tmp_path, "history", (0.51,) * 3)
    doc["S2"] = []
    assert decide(tmp_path, doc, monkeypatch)["status"] == "INVALID"


def test_small_positive_denominator_uses_the_evaluator_arithmetic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc = screen(tmp_path)
    for entry in doc["S1"].values():
        payload = json.loads((tmp_path / entry["evaluation"]).read_text())
        for row in payload["datasets"]:
            # The reference evaluator uses float64 for Skill. This ratio is 2/3.
            row.update(
                simple=0.5000000000000001, boosted_tree=0.49999999999999994, r0=0.5, skill=2 / 3
            )
        for task in payload["slices"].values():
            task["mean_skill"] = 2 / 3
        payload["primary"] = 2 / 3
        rewrite(tmp_path, entry, payload)
    assert decide(tmp_path, doc, monkeypatch)["reason"] == "KEEP_NATIVE"


def test_other_control_budgets_are_invalid_even_before_screening(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc = packet(tmp_path)
    doc["draws"]["equal-weight"] = 1440
    assert decide(tmp_path, doc, monkeypatch)["status"] == "INVALID"


@pytest.mark.parametrize("phase", ["S1", "S2"])
def test_consistent_but_unregistered_training_seeds_are_invalid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    doc = screen(tmp_path)
    for name in ("history", "nine-wide"):
        doc["S1"][name] = run_record(tmp_path, name, (0.6,) * 3)
    if phase == "S2":
        result = decide(tmp_path, doc, monkeypatch)
        approve(doc, result)
        doc["S2"] = {a: run_record(tmp_path, a, (0.6,) * 3, 36702) for a in result["s2_required"]}
    for entry in doc[phase].values():
        payload = json.loads((tmp_path / entry["evaluation"]).read_text())
        payload["training_config"]["seed"] = payload["training_seed"] = 36703
        rewrite(tmp_path, entry, payload)
    assert decide(tmp_path, doc, monkeypatch)["status"] == "INVALID"


def test_unlinked_packet_cannot_rank_an_arm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    doc = screen(tmp_path)
    doc["S1"]["history"] = run_record(tmp_path, "history", (0.8,) * 3)
    result = decide(tmp_path, doc, monkeypatch, fixture=False)
    assert result["status"] == "INVALID"
    assert "winner" not in result
    assert "proof" in result["reason"]
    doc["probe"]["proof"] = "proof.json"
    assert decide(tmp_path, doc, monkeypatch)["status"] == "INVALID"


def test_drop_duplicate_arm_and_enforce_total_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    doc = screen(tmp_path)
    doc["draws"]["revised-split"] = 1200
    assert decide(tmp_path, doc, monkeypatch)["status"] == "INVALID"
    doc = screen(tmp_path)
    for arm in ("history", "nine-wide"):
        doc["S1"][arm] = run_record(tmp_path, arm, (0.6,) * 3)
    update_cost(tmp_path, doc["S1"]["native"], observed_usd=57)
    result = decide(tmp_path, doc, monkeypatch)
    approve(doc, result)
    assert decide(tmp_path, doc, monkeypatch)["reason"] == "S2_OVER_BUDGET"
