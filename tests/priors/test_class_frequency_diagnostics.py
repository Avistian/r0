"""Finite imbalance, missing support classes and fit exposure remain visible."""

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


@pytest.mark.parametrize("policy", ["support", "population"])
def test_frequency_report_counts_fit_exposure_and_archive(policy: str, tmp_path: Path) -> None:
    recipe = p.ClassFrequencyRecipe(
        p.LinearRecipe(rows=16, context_rows=1, features=2, signal_features=2, active_features=2),
        p.ClassFrequencyPrior((0.2, 0.5, 2.0)),
        population=policy,
    )
    task = p.generate_task(recipe, seed=31, task_id=7)
    before = task.targets.clone()
    report = p.class_frequency_diagnostics(task)
    for name, indices in (
        ("all", range(16)),
        ("support", task.context_indices),
        ("query", task.query_indices),
    ):
        counts = Counter(int(task.targets[int(i)]) for i in indices)
        assert report[name]["counts"] == [counts[i] for i in range(3)]
        assert report[name]["absent_classes"] == [
            task.classes[i] for i in range(3) if not counts[i]
        ]
    assert len(report["support"]["absent_classes"]) == 2
    assert report["support"]["single_class"]
    assert report["query_rows_used_for_fit"] == (0 if policy == "support" else 15)
    if policy == "support":
        # One calibration row gives two identical thresholds; equality goes to the last class.
        assert report["distinct_thresholds"] == 1
        assert report["support"]["counts"] == [0, 0, 1]
        assert report["support"]["total_variation_from_sampled_masses"] == pytest.approx(
            1 - report["sampled_masses"][2]
        )
    seen = {int(task.targets[int(i)]) for i in task.context_indices}
    absent = sum(int(task.targets[int(i)]) not in seen for i in task.query_indices)
    assert report["query_rows_with_classes_absent_from_support"] == absent
    assert report["query_fraction_with_classes_absent_from_support"] == absent / 15
    assert report["filter_applied"] is False
    assert report["downstream_quality"] == "NOT_MEASURED"
    torch.testing.assert_close(task.targets, before, rtol=0, atol=0)
    path = tmp_path / "frequency.zip"
    g.save_group(path, [(7, task)], max_bytes=8_000_000)
    assert p.class_frequency_diagnostics(next(g.load_group(path))) == json.loads(json.dumps(report))
    with pytest.raises(ValueError, match="semantic replay"):
        p.class_frequency_diagnostics(replace(task, targets=(task.targets + 1) % 3))
