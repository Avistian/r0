"""Context-only evidence distinguishes authored nonlinear and irreducible controls."""

import importlib.util
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "scripts" / "verify_tree_difficulty"


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_context_evidence_ignores_queries_but_responds_to_context_targets():
    cases, probe = load("cases"), load("probe")
    task, _, _, _ = cases.construct("oblivious-xor", 0)
    report = probe.measure(task)
    probe.verify_query_independence(task, report)
    targets = task.targets.clone()
    targets[task.context_indices] = 0
    changed = probe.measure(replace(task, targets=targets))
    assert changed != report
    assert changed["tree_comparator"]["mse"] == 0


def test_fixed_controls_do_not_equate_weak_probe_difficulty_with_noise():
    cases, probe = load("cases"), load("probe")
    xor, _, _, _ = cases.construct("oblivious-xor", 0)
    noise, _, _, _ = cases.construct("pure-noise", 0)
    learned, irreducible = probe.measure(xor), probe.measure(noise)
    assert learned["difficulty_ppm"] > irreducible["difficulty_ppm"]
    assert learned["tree_comparator"]["skill_over_context_mean"] > 0.5
    assert irreducible["tree_comparator"]["skill_over_context_mean"] < 0


def test_undefined_skill_keeps_its_report_denominator():
    probe = load("probe")
    result = probe.summarize([{"tree_context_skill": None, "difficulty_ppm": 0}])
    assert result["available"] == 1
    assert result["skill_available"] == 0
    assert result["mean_tree_context_skill"] is None
    assert probe.summarize([])["available"] == 0
