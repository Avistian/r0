"""Development-only checks. All data read by these tests are generated in memory."""

import hashlib
import math
from collections import Counter
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import comparison, model
from r0.modules.episodes import Feature, PredictorView, Row

pytestmark = pytest.mark.usefixtures("architecture35_scripts")


def example(c: int, q: int, *, classification: bool = True) -> PredictorView:
    classes = ("0", "1") if classification else ()
    return PredictorView(
        "binary" if classes else "regression",
        (Feature("value", "continuous"),),
        tuple(Row(str(i), (i % 5,)) for i in range(c)),
        tuple(str(i % 2) if classes else i / 10.0 for i in range(c)),
        tuple(Row(f"q{i}", (i + 0.3,)) for i in range(q)),
        classes,
        "context" if classes else None,
    )


def test_local_extra_queries_leave_training_caps_unchanged() -> None:
    v = example(60000, 128)
    actual = model.pack_monitor(v)
    assert actual.numeric.shape == (60128, 1)
    original = replace(model.LearnerConfig.a100(), max_context=60000)
    with pytest.raises(ValueError, match="total rows"):
        model.pack(v, original, torch.device("cpu"))
    with pytest.raises(ValueError, match="monitoring envelope"):
        model.pack_monitor(example(8, 129))
    with pytest.raises(TypeError, match="query targets"):
        model.pack_monitor(dict(targets=[0]))  # type: ignore[arg-type]


@pytest.mark.parametrize("classification", [True, False])
@pytest.mark.parametrize("trunk", ["tabicl", "axial", "latent-row"])
def test_development_score_matches_query_only_public_predictor(
    classification: bool, trunk: Any
) -> None:
    reader = import_module("graph_supply.dev_panel")
    v = example(65, 13, classification=classification)
    cfg = model.TabICLv2Config(
        "classification" if classification else "regression", "cpu", v2_layout=True, trunk=trunk
    )
    net = model.TabICLv2(cfg, rng=torch.Generator().manual_seed(7)).eval()
    with torch.inference_mode():
        direct = net(v)
    expected = direct.raw[:, :2] if classification else direct.values[:, 0]
    observed = reader.predict(net, v)
    np.testing.assert_allclose(observed, expected.numpy(), atol=2e-5, rtol=2e-5)
    altered = replace(v, queries=v.queries[:1])
    np.testing.assert_allclose(reader.predict(net, altered), observed[:1], atol=2e-5, rtol=2e-5)
    with pytest.raises(ValueError, match="evaluation mode"):
        reader.predict(net.train(), v)


def test_log_loss_uniform_normalization_and_regression_scales() -> None:
    scores = import_module("graph_supply.dev_panel").metrics
    classes = ("a", "b", "c")
    logits = np.log([[0.6, 0.2, 0.2], [0.4, 0.2, 0.4], [0.2, 0.1, 0.7]])
    x = scores(classes, classes, classes, logits)
    assert x["log_loss"] == pytest.approx(-math.log(0.6 * 0.2 * 0.7) / 3)
    assert x["accuracy"] == pytest.approx(2 / 3)
    assert x["normalized_accuracy"] == pytest.approx(0.5)
    assert x["constant_loss"] == pytest.approx(math.log(3))
    assert x["relative_loss"] == pytest.approx(x["log_loss"] / math.log(3))
    y = scores([1, 3], (), [1, 3], [1, 2])
    assert y["rmse"] == pytest.approx(math.sqrt(0.5))
    assert y["relative_loss"] == y["rmse"]
    assert y["r2"] == 0.5
    with pytest.raises(ValueError, match="R-squared"):
        scores([1, 3], (), [1, 1], [9, 9])
    with pytest.raises(ValueError, match="invalid development"):
        scores(classes, classes, classes, np.full_like(logits, np.nan))


def test_fixed_local_panel_has_no_external_cohorts_or_discovery(tmp_path: Path) -> None:
    panel = import_module("graph_supply.dev_panel")
    specs = panel.descriptors("fast")
    assert [i for i, _ in specs] == [1, 3, 4, 19, 23, 28, 43, 46, 48]
    assert Counter(s.task for _, s in specs) == dict(binary=3, multiclass=3, regression=3)
    for stage, n in zip("ABC", (29, 21, 5), strict=True):
        full = panel.descriptors(stage)
        assert len(full) == 48
        assert sum(s.rows >= panel.CAPS[stage] + 128 for _, s in full) == n
    for invalid in ("D16", "25", "../anything.csv", "report"):
        with pytest.raises(ValueError, match="scope"):
            panel.descriptors(invalid)
    for _, s in panel.descriptors("A"):
        (tmp_path / f"{s.did}.parquet").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="unapproved development inputs"):
        panel.sources(tmp_path)


def test_disjoint_query_sets_nested_context_and_authenticated_table(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = import_module("pyarrow.parquet")
    f = tmp_path / "1.parquet"
    pq.write_table(pa.table({"feature": range(5200), "target": [0, 1] * 2600}), f)
    source = hashlib.sha256(f.read_bytes()).hexdigest()
    spec = comparison.ArenaDataset(1, 5200, 1, 2)

    def split(k: int, n: int) -> Any:
        return comparison.arena_monitor(
            tmp_path,
            spec,
            context_cap=n,
            split=k,
            expected_sha256=source,
            query_rng=np.random.default_rng([35081, spec.did]),
            support_rng=np.random.default_rng([35082, spec.did, k]),
        ).episode

    a, b = split(0, 2048), split(0, 60000)
    assert len(a.context) == 2048
    assert a.context == b.context[:2048]
    assert a.queries == b.queries
    assert len(b.context) == 5200 - 128
    assert set(a.query_ids).isdisjoint(split(1, 2048).query_ids)
    assert set(b.query_ids).isdisjoint(r.id for r in b.context)
    assert a.episode_id == split(0, 2048).episode_id
    with pytest.raises(ValueError, match="split"):
        split(2, 2048)
    f.write_bytes(b"tamper")
    with pytest.raises(ValueError, match="source changed"):
        split(0, 2048)
