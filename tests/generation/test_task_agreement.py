"""Literal observed-target agreements at the public offline-audit boundary."""

from dataclasses import replace

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def regression(values: tuple[float, ...]):
    n = len(values)
    task = p.generate_task(
        p.LinearRecipe(
            rows=16, context_rows=16 - n, features=1, signal_features=1, active_features=1
        ),
        seed=3,
        task_id=0,
    )
    return replace(
        task,
        inputs=torch.arange(16, dtype=torch.float64).reshape(-1, 1),
        feature_schema=(p.TrainingFeature("continuous"),),
        targets=torch.tensor((0.0,) * (16 - n) + values, dtype=torch.float64),
        context_indices=torch.arange(16 - n),
        query_indices=torch.arange(16 - n, 16),
    )


def test_literal_anticorrelation_and_constants_have_distinct_denominators() -> None:
    report = g.task_agreement_report(
        [
            regression((-3.0, -1.0, 1.0, 3.0)),
            regression((3.0, 1.0, -1.0, -3.0)),
            regression((2.0, 2.0, 2.0, 2.0)),
        ]
    )
    assert report["candidate_pairs"] == report["eligible_pairs"] == 3
    assert report["measured_pairs"] == 1
    assert report["undefined_reasons"] == {"constant-target": 2}
    assert report["pairs"][0]["correlation"] == pytest.approx(-1.0)
    assert [pair["correlation"] for pair in report["pairs"][1:]] == [None, None]
    assert report["downstream_benefit"] == "NOT_MEASURED"


def test_distinct_observed_rows_are_ineligible_instead_of_zero_agreement() -> None:
    a = regression((-3.0, -1.0, 1.0, 3.0))
    report = g.task_agreement_report(
        [a, replace(a, inputs=a.inputs + 1), replace(a, inputs=a.inputs + 2)]
    )
    assert report["candidate_pairs"] == 3
    assert report["eligible_pairs"] == report["measured_pairs"] == 0
    assert report["ineligible_reasons"] == {"observed-inputs": 3}
    assert all(pair["correlation"] is None for pair in report["pairs"])
    assert all(pair["status"] == "INELIGIBLE" for pair in report["pairs"])


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("query", "query-row-alignment"),
        ("context", "context-row-alignment"),
        ("schema", "feature-schema"),
        ("dtype", "input-dtype"),
        ("shape", "input-shape"),
        ("targets", "target-dtype"),
    ],
)
def test_pair_eligibility_names_alignment_mismatches(change: str, reason: str) -> None:
    a = regression((-3.0, -1.0, 1.0, 3.0))
    variants = {
        "query": replace(a, query_indices=a.query_indices.flip(0)),
        "context": replace(a, context_indices=a.context_indices.flip(0)),
        "schema": replace(a, feature_schema=(p.TrainingFeature("count"),)),
        "dtype": replace(a, inputs=a.inputs.float()),
        "shape": replace(
            a, inputs=a.inputs.repeat(1, 2), feature_schema=(p.TrainingFeature("continuous"),) * 2
        ),
        "targets": replace(a, targets=a.targets.float()),
    }
    report = g.task_agreement_report([a, variants[change]])
    assert report["eligible_pairs"] == 0
    assert reason in report["ineligible_reasons"]


def test_classification_disagreement_is_not_label_code_correlation() -> None:
    a = replace(regression((0.0, 0.0, 1.0, 1.0)), task_type="binary", classes=("no", "yes"))
    b = replace(a, targets=torch.tensor([0.0] * 12 + [0.0, 1.0, 1.0, 1.0], dtype=torch.float64))
    report = g.task_agreement_report([a, b])
    pair = report["pairs"][0]
    assert pair["disagreement_count"] == 1
    assert pair["query_rows"] == 4
    assert pair["disagreement_fraction"] == 0.25
    assert pair["correlation"] is None
    assert report["classification_measured_pairs"] == 1
    assert report["regression_measured_pairs"] == 0
    mismatch = g.task_agreement_report([a, replace(b, classes=("yes", "no"))])
    assert mismatch["ineligible_reasons"] == {"class-vocabulary": 1}


def test_empty_and_single_query_reports_are_explicit() -> None:
    assert g.task_agreement_report([])["candidate_pairs"] == 0
    a = regression((1.0, 2.0, 3.0, 4.0))
    for indices in (torch.tensor([], dtype=torch.int64), torch.tensor([15])):
        b = replace(a, query_indices=indices)
        report = g.task_agreement_report([b, b])
        assert report["undefined_reasons"] == {"insufficient-query-rows": 1}
        assert report["measured_pairs"] == 0


def test_extreme_finite_targets_have_finite_correlation() -> None:
    a = regression((-1e308, -5e307, 5e307, 1e308))
    assert g.task_agreement_report([a, a])["pairs"][0]["correlation"] == pytest.approx(1.0)


def test_caps_fail_before_numeric_conversion(monkeypatch: pytest.MonkeyPatch) -> None:
    a = regression((1.0, 2.0, 3.0, 4.0))

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("numeric copy happened before cap")

    monkeypatch.setattr(torch.Tensor, "numpy", forbidden)
    with pytest.raises(ValueError, match="byte limit"):
        g.task_agreement_report([a], max_bytes=1)


@pytest.mark.parametrize(
    "indices",
    [torch.tensor([-1]), torch.tensor([16]), torch.tensor([1.0, 2.0]), torch.tensor([1, 1])],
)
def test_malformed_query_indices_are_rejected(indices: torch.Tensor) -> None:
    a = regression((1.0, 2.0, 3.0, 4.0))
    with pytest.raises(ValueError, match="indices"):
        g.task_agreement_report([replace(a, query_indices=indices)])


def test_audit_leaves_rng_and_tasks_unchanged() -> None:
    a = regression((1.0, 2.0, 3.0, 4.0))
    rng = torch.random.get_rng_state().clone()
    targets = a.targets.clone()
    g.task_agreement_report([a, a])
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert torch.equal(a.targets, targets)


def test_all_alignment_reasons_are_retained() -> None:
    a = regression((1.0, 2.0, 3.0, 4.0))
    b = replace(a, inputs=a.inputs + 1, query_indices=a.query_indices.flip(0))
    report = g.task_agreement_report([a, b])
    assert report["ineligible_pairs"] == 1
    assert report["ineligible_reasons"] == {"query-row-alignment": 1, "observed-inputs": 1}


def test_undeclared_schema_is_ineligible() -> None:
    a = replace(regression((1.0, 2.0, 3.0, 4.0)), feature_schema=())
    report = g.task_agreement_report([a, a])
    assert report["ineligible_reasons"] == {"undeclared-feature-schema": 1}
