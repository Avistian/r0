"""Private data and a GPU are unnecessary to check pairing and feature accounting."""

import json
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch

from r0.modules import model


def diagnostic(name: str, patch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[2]
    paths = ["docs/verification/issue367/tabicl", "scripts/mixture367", "scripts"]
    patch.setattr(sys, "path", [*(str(root / p) for p in paths), *sys.path])
    return import_module(name)


def test_one_source_per_four_windows_and_no_double_counting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    audit = diagnostic("category_origins", monkeypatch)
    rows = [
        dict(identity="a", arm="native", active=3),
        dict(identity="b", arm="equal-weight", active=4),
        dict(identity="c", arm="history", active=2),
    ]
    masks = {"a": "NCC", "c": "CN"}
    counts = dict(
        tables=12,
        features=36,
        categorical_features=8,
        categorical_tables=4,
        binary=4,
        regression=8,
        multiclass=0,
    )
    result = audit.tally_windows(rows, masks, counts)
    assert result["original"] == {
        "graph_numeric": 2,
        "graph_category": 3,
        "equal_numeric": 2,
        "equal_category": 2,
    }
    assert result["tables"] == {"original_typed": 1, "original_generated_or_typed": 3}
    assert result["tasks"] == {"binary": 1, "multiclass": 0, "regression": 2}
    for key, bad in [
        ("tables", 9),
        ("features", 32),
        ("categorical_features", 20),
        ("categorical_features", 7),
        ("categorical_tables", 8),
        ("categorical_tables", 0),
        ("regression", 4),
    ]:
        with pytest.raises(ValueError, match="coverage|population|typed category"):
            audit.tally_windows(rows, masks, {**counts, key: bad})
    with pytest.raises(ValueError, match="unmatched graph inputs"):
        audit.tally_windows(rows, {**masks, "a": "CC"}, counts)
    with pytest.raises(ValueError, match="population"):
        audit.tally_windows([rows[0], rows[1], {**rows[2], "identity": "a"}], masks, counts)


def test_binary_inventory_counts_overlapping_sources_once_and_uses_only_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    audit = diagnostic("binary_supply", monkeypatch)
    meta = dict(context_targets=["x"] * 3000 + ["y"] * 72, classes=["x", "y"])
    split = audit.shares(meta)
    assert split == [18 / 768] * 4
    assert audit.shares(dict(meta, query_targets=["x"] * 512)) == split
    for bad in (["x"] * 3072, ["a", "b", "c"] * 1024, ["x"] * 3069 + ["y"] * 3):
        with pytest.raises(ValueError, match="binary"):
            audit.shares(dict(meta, context_targets=bad))
    available = [
        ("key-1", split, True),
        ("key-1", [0.5] * 4, False),
        ("key-2", [0.2] * 4, True),
        ("key-3", [0.199, 0.201] * 2, False),
    ]
    report = audit.capacity(available)
    assert report["delivered"] == 4
    assert report["distinct"] == 3
    assert report["with_categories"] == 2
    assert report["any_view_below_20pct"] == 2
    assert report["all_views_below_20pct"] == 1
    assert report["all_views_below_10pct"] == 1
    assert report["windows"]["binary"] == 16
    assert report["windows"]["below_20pct"] == 6
    for values in ([0.1] * 3, [0.0] * 4, [0.6] * 4, [np.nan] * 4):
        with pytest.raises(ValueError, match="shares"):
            audit.capacity([("key-1", values, True)])


def test_transformed_columns_need_a_second_consistent_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    audit = diagnostic("category_origins", monkeypatch)
    entry = dict(identity="id", observed="?CN?", provenance="CCNN")
    assert audit.recover("id", "?CN?", 2, entry) == "CCNN"
    for changes in (
        dict(observed="CCCC"),
        dict(provenance="CNCN"),
        dict(provenance="CCNC"),
        dict(provenance="?CN?"),
        dict(identity="other"),
    ):
        with pytest.raises(ValueError, match="disagree"):
            audit.recover("id", "?CN?", 2, {**entry, **changes})


def test_permuted_columns_with_identical_values_have_distinct_origins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rewrites = diagnostic("graph_rewrites", monkeypatch)
    row = dict(address=3794536, shape="narrow")
    # Two indistinguishable features can come from different graph node types.
    source = np.tile(np.arange(8), (6, 1))
    order = np.random.default_rng([37205, 3794536]).permutation(8)[:3]
    source[:, order[0]] = source[:, order[1]]
    reduced = source[:, order]
    assert np.array_equal(rewrites.narrow(row, source, reduced), order)
    with pytest.raises(ValueError, match="width reduction"):
        rewrites.narrow(row, source, reduced + 1)


def test_keep_seeds_together_and_weight_tasks_equally(monkeypatch: pytest.MonkeyPatch) -> None:
    stats = diagnostic("screen_mixtures", monkeypatch)
    tasks = ["binary"] * 29 + ["multiclass"] * 7 + ["regression"] * 12
    panel = [dict(task=t, categorical=i % 2) for i, t in enumerate(tasks)]
    # Opposite deviations cancel within each dataset. Resampling seeds as separate
    # observations would produce a nonzero interval despite their exact cancellation.
    means = np.array([0.03 if t == "binary" else 0.0 for t in tasks])
    noise = np.tile([-0.02, 0.02], 24)
    paired = np.stack((means - noise, means + noise))
    effect = stats.contrast(panel, paired, True)
    assert effect["gain"] == pytest.approx(0.01)
    assert effect["interval"] == pytest.approx([0.01, 0.01])
    assert effect["bonferroni"]["interval"] == pytest.approx([0.01, 0.01])
    assert effect["positive_both_and_adjusted"]
    assert effect["wins_every_seed"] == 29
    # A positive paired interval alone cannot override one seed losing.
    losing = np.stack((means - 0.02, means + 0.02))
    assert not stats.contrast(panel, losing, True)["positive_both_and_adjusted"]
    with pytest.raises(ValueError, match="both seeds"):
        stats.contrast(panel, paired[:1], True)
    paired[0, 0] = np.nan
    with pytest.raises(ValueError, match="matched dataset"):
        stats.contrast(panel, paired, True)


@pytest.mark.parametrize("role", ["classification", "regression"])
def test_full_vocabulary_diagnostic_recovers_seen_levels_without_changing_checkpoint(
    monkeypatch: pytest.MonkeyPatch, role: str
) -> None:
    audit = diagnostic("check_retention", monkeypatch)
    regression = role == "regression"
    cfg = model.TabICLv2Config(
        profile="cpu", task="regression" if regression else "classification", v2_layout=True
    )
    net = model.TabICLv2(cfg, rng=torch.Generator().manual_seed(7)).eval()
    fingerprint = model.weight_fingerprint(net)
    task = "regression" if regression else "binary"
    for levels in (8, 320):
        x, _ = audit.panel.example(task, f"lookup-{levels}", 0)
        default, before = audit.predict(net, x, False)
        alternate, after = audit.predict(net, x, True)
        with torch.inference_mode():
            assert torch.equal(net(x).raw, default.raw)
        assert alternate.query_ids == default.query_ids
        assert len(after[after >= 3].unique()) == levels
        assert len(before[before >= 3].unique()) == min(32, levels)
        if levels == 8:
            assert torch.equal(default.raw, alternate.raw)
        else:
            assert (before == 2).any()
            assert not (after == 2).any()
            assert not torch.equal(default.raw, alternate.raw)
    assert model.weight_fingerprint(net) == fingerprint


def test_released_retention_control_is_bound_to_the_verified_local_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    audit = diagnostic("retention_transfer", monkeypatch)
    pin = audit.read(audit.DOC / "released-path.json")
    meta = pin["model"]
    local = tmp_path / "official" / "through-r0"
    local.mkdir(parents=True)
    # The paired comparison must also work in the offline environment without
    # importing TabICL or having the official weights present.
    code = audit.queries.write(local / "private.json", meta, [])
    fake = dict(pin, private_sha256=code)
    (local / "comparison.json").write_text(json.dumps(fake))
    (local / "report.json").write_text(json.dumps(dict(private_sha256=code, rows=[])))
    with pytest.raises(ValueError, match="released control"):
        audit.inputs(tmp_path, "released")
    monkeypatch.setattr(audit, "DOC", tmp_path)
    (tmp_path / "released-path.json").write_text(json.dumps(fake))
    label, _, settings, predictions, _ = audit.inputs(tmp_path, "released")
    assert (label, settings, predictions) == ("released-through-r0", meta, [])
    (local / "private.json").write_bytes(b"edited")
    with pytest.raises(ValueError, match="digest changed"):
        audit.inputs(tmp_path, "released")


def test_companion_ranks_do_not_pool_predictions_or_prefer_one_side_of_a_tie(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    companion = diagnostic("development_scores", monkeypatch)
    # Each block is a seed. Rows are data sets, columns are methods.
    losses = np.array([[[1, 1, 4], [3, 5, 1]], [[2, 1, 0], [1, 1, 1]]], dtype=float)
    result = companion.ranks(losses)
    assert result.tolist() == [[[1.5, 1.5, 3], [2, 3, 1]], [[3, 2, 1], [2, 2, 2]]]
    assert np.array_equal(companion.ranks(losses * 100), result)
    for bad in (np.nan, np.inf, -1):
        losses[0, 0, 0] = bad
        with pytest.raises(ValueError, match="losses"):
            companion.ranks(losses)


def test_category_counts_distinguish_rare_from_novel_and_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transfer = diagnostic("retention_transfer", monkeypatch)
    panel = diagnostic("mixture367.tabicl_panel", monkeypatch)
    cfg = model.LearnerConfig.a100(scale="small", max_features=512)
    for family in ("lookup-8", "unseen", "missing", "wide"):
        view, _ = panel.example("binary", family, 0)
        assert transfer.audit_codes(view, cfg) == (0, 0)
    view, _ = panel.example("binary", "lookup-320", 0)
    affected, pooled = transfer.audit_codes(view, cfg)
    assert affected == 1
    assert 0 < pooled < len(view.queries)


def test_context_comparison_excludes_nulls_and_pairs_widths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    analysis = diagnostic("control_panels", monkeypatch)
    rows = [
        dict(
            task=task,
            family=family,
            draw=draw,
            short_constant=1.0,
            short=1.0,
            long_constant=1.0,
            long=0.25 if draw < 4 else 0.6,
        )
        for task, family, draw in analysis.stress.schedule()
    ]
    with pytest.raises(ValueError, match="signal"):
        analysis.strata(rows)
    signal = [r for r in rows if r["family"] != "null"]
    groups = analysis.strata(signal)
    assert set(groups) == {"binary", "multiclass"}
    for group in groups.values():
        assert group["balanced"]["long"] == pytest.approx(0.6)
        assert group["skewed"]["long"] == pytest.approx(0.25)
        assert group["skewed"]["short"] == pytest.approx(0)
    broken = [dict(row) for row in signal]
    broken[0]["draw"] = 1
    with pytest.raises(ValueError, match="signal"):
        analysis.strata(broken)


def test_class_recoding_measures_changes_after_undoing_the_permutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    check = diagnostic("order_study", monkeypatch)
    original = torch.tensor([[0.7, 0.1, 0.2], [0.2, 0.3, 0.5], [0.0, 0.4, 0.6]])
    unpermuted = torch.tensor([[0.3, 0.5, 0.2], [0.2, 0.5, 0.3], [0.6, 0.4, 0.0]])
    order = [1, 2, 0]
    changed = unpermuted[:, np.argsort(order)]
    labels = [0, 1, 1]
    result = check.disagreement(original, changed, labels, order)
    assert result["flipped"] == 3
    assert result["lost"] == 1
    assert result["gained"] == 1
    assert result["both_wrong"] == 1
    assert result["mean_tv"] == pytest.approx((0.4 + 0.2 + 0.6) / 3)
    same = check.disagreement(original, original[:, np.argsort(order)], labels, order)
    assert same["flipped"] == same["lost"] == same["gained"] == same["both_wrong"] == 0
    assert same["mean_tv"] == 0
    for bad in ([1, 2, 2], [1, 2], [-1, 1, 0]):
        with pytest.raises(ValueError, match="permutation"):
            check.disagreement(original, changed, labels, bad)
    with pytest.raises(ValueError, match="labels"):
        check.disagreement(original, changed, [0, 1], order)


def test_order_study_distinguishes_early_export_from_shorter_optimizer_schedule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    check = diagnostic("order_study", monkeypatch)
    probe = diagnostic("mixture367.modal_reference", monkeypatch)
    spec = probe.spec("v2-10000-a")
    early = dict(steps=2500, status="SEGMENT_COMPLETE", spec=spec)
    label = "paper-v2-10000-a-step-2500"
    check.validate(label, early)
    complete = dict(early, steps=10000, status="MEASURED")
    check.validate("paper-v2-10000-a", complete)
    for wrong in (
        complete,
        dict(early, steps=2000),
        dict(early, status="MEASURED"),
        dict(early, spec=probe.spec("v2-2500-a")),
        dict(early, spec=probe.spec("v2-10000-b")),
    ):
        with pytest.raises(ValueError, match="checkpoint"):
            check.validate(label, wrong)


def test_minority_comes_only_from_context_and_average_precision_groups_ties(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    audit = diagnostic("binary_transfer", monkeypatch)
    c = ("a", "b")
    support = ["a"] + ["b"] * 9
    truth = ["a", "b", "a", "a"]
    p = np.array([[0.8, 0.2], [0.8, 0.2], [0.7, 0.3], [0.1, 0.9]])
    result = audit.measure(c, support, truth, p)
    assert result["minority_index"] == 0
    assert result["below_20"]
    assert result["query_rate"] == 0.75
    assert result["ap"] == pytest.approx((1 / 2 + 2 / 3 + 3 / 4) / 3)
    assert result["auc"] == pytest.approx(0.5 / 3)
    assert result["minority_brier"] == pytest.approx(2 * (0.04 + 0.09 + 0.81) / 4)
    assert result["other_brier"] == pytest.approx(2 * 0.64 / 4)
    swapped = audit.measure(c[::-1], support, truth[::-1], p[::-1, ::-1])
    assert swapped["minority_index"] == 1
    assert swapped["ap"] == pytest.approx(result["ap"])
    assert swapped["skill"] == pytest.approx(result["skill"])
    exact = audit.measure(c, ["a"] + ["b"] * 4, truth, np.full((4, 2), 0.5))
    assert not exact["below_20"]
    assert exact["ap"] == pytest.approx(0.75)
    assert exact["auc"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="both classes"):
        audit.measure(c, support, ["a"] * 4, p)
    with pytest.raises(ValueError, match="probabilities"):
        audit.measure(c, support, truth, p * 0.9)


def test_binary_skill_decomposition_remains_paired_across_seeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    audit = diagnostic("binary_transfer", monkeypatch)
    c = ("a", "b")
    support = ["a"] + ["b"] * 3
    truth = ["a", "b"]
    perfect = audit.measure(c, support, truth, np.eye(2))
    control = audit.measure(c, support, truth, [[0.25, 0.75], [0.25, 0.75]])
    wrong = audit.measure(c, support, truth, 1 - np.eye(2))
    result = audit.contrast([[perfect], [wrong]], [[control]])
    assert result["skill"]["seeds"] == pytest.approx([1.0, wrong["skill"]])
    assert result["skill"]["gain"] == pytest.approx((1.0 + wrong["skill"]) / 2)
    assert result["skill"]["interval"] == pytest.approx([result["skill"]["gain"]] * 2)
    assert result["minority"]["seeds"][0] == pytest.approx(0.9)
    assert result["other"]["seeds"][0] == pytest.approx(0.1)
    assert result["auc"]["gain"] == pytest.approx(0)
    with pytest.raises(ValueError, match="constant"):
        audit.contrast([[perfect], [wrong]], [[dict(control, constant=0.1)]])
