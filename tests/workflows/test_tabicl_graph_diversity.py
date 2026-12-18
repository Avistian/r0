"""Diversity depends only on the feature rows that supply context."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def diverse(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[2]
    paths = ["docs/verification/issue367/tabicl", "scripts/mixture367", "scripts"]
    monkeypatch.setattr(sys, "path", [*(str(root / p) for p in paths), *sys.path])
    return import_module("diverse_graph")


def test_support_includes_disjoint_windows_and_ignores_all_queries(diverse: ModuleType) -> None:
    labels = tuple(["no", "yes"] * 1536)
    classes = ("no", "yes")
    x = np.arange(4096, dtype=np.float32)[:, None]
    view = SimpleNamespace(values=x, context_targets=labels, classes=classes)
    assert diverse.coverage(view) == [3072, 768, 768, 768, 768]
    order = import_module("mixture367.training_windows").partition(labels, classes)
    x[order[2]] = 0
    values = diverse.coverage(view)
    assert values[0] >= 2304
    assert values[1:] == [768, 768, 1, 768]
    assert not diverse.enough(values)
    x[3072:] = np.nan
    assert diverse.coverage(view) == values


def test_signed_zeroes_and_dictionary_positions_preserve_counts(diverse: ModuleType) -> None:
    values = np.asarray([[-0.0, 0.0], [0.0, 0.0], [0.0, 1.0]] * 1024, dtype=np.float32)
    rows = tuple(SimpleNamespace(values=(float(x), str(57 - int(k)))) for x, k in values)
    labels = (1.0,) * 3072
    raw = SimpleNamespace(context=rows, context_targets=labels, classes=())
    saved = SimpleNamespace(values=values, context_targets=labels, classes=())
    assert diverse.coverage(raw) == diverse.coverage(saved) == [2] * 5
    assert np.signbit(values[0, 0])
    assert diverse.enough([1536] + [384] * 4)
    assert not diverse.enough([1535] + [386] * 4)
    for invalid in ([True] * 5, [3072], [3072] + [769] * 4, [0] * 5, [3072] + [1] * 4):
        with pytest.raises(ValueError, match="distinct"):
            diverse.enough(invalid)


def test_failed_support_has_no_training_payload(diverse: ModuleType) -> None:
    row = dict(reason="accepted", sha256="before", source_sha256="draw", identity="address")
    small = diverse.decide(row, [8] * 5)
    assert small["reason"] == "support_repetition"
    assert small["source_sha256"] == "draw"
    assert "sha256" not in small
    assert "support_distinct" not in row
    assert row["sha256"] == "before"
    kept = diverse.decide(row, [3072] + [768] * 4)
    assert kept["reason"] == "accepted"
    assert kept["sha256"] == "before"
    with pytest.raises(ValueError, match="accepted"):
        diverse.decide(dict(row, reason="target_copy"), [3072] + [768] * 4)


def test_only_next_attempt_at_same_address_can_supply_replacement(diverse: ModuleType) -> None:
    req = import_module("typed_graph").proposal(77, 4)
    proposals = list(diverse.remaining(req, 7))
    assert [(p.slot, p.attempt) for p in proposals] == [(77, 5), (77, 6)]
    for p in proposals:
        assert (p.task, p.classes, p.width, p.quarters) == (
            req.task,
            req.classes,
            req.width,
            req.quarters,
        )
    assert not list(diverse.remaining(req, 5))


def test_original_history_and_eligible_payload_cannot_change(diverse: ModuleType) -> None:
    audit = import_module("audit_typed_graph")
    row = dict(reason="accepted", sha256="before", source_sha256="draw", identity="address")
    failed = dict(reason="nonfinite_graph")
    many = [2500] + [732] * 4
    kept = diverse.decide(row, many)
    old = [failed, row]
    assert not audit.check_prefix(old, [failed, kept], many)
    few = [20] * 5
    rejected = diverse.decide(row, few)
    replacement = dict(kept, identity="next")
    assert audit.check_prefix(old, [failed, rejected, replacement], few)
    for changed in (
        [failed, rejected],
        [rejected, replacement],
        [failed, kept, replacement],
        [failed, rejected, replacement],
        [failed, dict(kept, sha256="other")],
        [dict(failed, reason="target_copy"), kept],
    ):
        with pytest.raises(ValueError, match="parent"):
            audit.check_prefix(old, changed, many)
    with pytest.raises(ValueError, match="parent"):
        audit.check_prefix(old, [failed, rejected], few)


def test_each_new_offer_must_pass_diversity_before_acceptance(diverse: ModuleType) -> None:
    audit = import_module("audit_typed_graph")
    first = dict(reason="accepted", support_distinct=[2300] + [650] * 4)
    low = dict(reason="support_repetition", support_distinct=[24] * 5)
    for row in [first, low, dict(reason="nonfinite_graph")]:
        audit.check_diversity(row, True)
    for row in (
        dict(reason="accepted"),
        dict(first, reason="support_repetition"),
        dict(low, reason="accepted"),
        dict(low, reason="target_copy"),
    ):
        with pytest.raises(ValueError, match="diversity"):
            audit.check_diversity(row, True)
    with pytest.raises(ValueError, match="diversity"):
        audit.check_diversity(low, False)


def test_assembly_binds_the_original_log_and_replacement_counts(
    diverse: ModuleType, tmp_path: Path
) -> None:
    pool = import_module("graph_pool")
    (tmp_path / "selection.jsonl").write_bytes(b"first draw")
    digest = diverse.sha(b"first draw")
    proof = dict(selection_sha256=digest, tables=384, replaced=40, extra_proposals=130)
    assert pool.parent_receipt(tmp_path, proof, digest, 384) == proof
    for bad in (
        dict(proof, selection_sha256="wrong"),
        dict(proof, tables=383),
        dict(proof, replaced=385),
        dict(proof, extra_proposals=39),
    ):
        with pytest.raises(ValueError, match="parent"):
            pool.parent_receipt(tmp_path, bad, digest, 384)
    (tmp_path / "selection.jsonl").write_bytes(b"different draw")
    with pytest.raises(ValueError, match="parent"):
        pool.parent_receipt(tmp_path, proof, digest, 384)


def test_replacement_report_uses_assigned_addresses_only(diverse: ModuleType) -> None:
    report = import_module("graph_profile")
    proposal = import_module("typed_graph").proposal
    original = [(dict(sha256="a"), proposal(768, 2)), (dict(sha256="b"), proposal(769, 0))]
    changed = dict(sha256="c", support_distinct=[2300] + [670] * 4)
    kept = dict(sha256="b", support_distinct=[1900] + [580] * 4)
    current = [(changed, proposal(768, 7)), (kept, proposal(769, 0))]
    summary = report.replacements(original, current)
    assert summary["replaced"] == 1
    assert summary["extra_proposals"] == 5
    assert summary["minimum_distinct"] == 1900
    assert summary["minimum_distinct_per_window"] == 580
    assert summary["by_task"] == {"binary": 1}
    for bad in [proposal(768, 1), proposal(768, 2), proposal(816, 7)]:
        with pytest.raises(ValueError, match="assigned"):
            report.replacements(original, [(changed, bad), current[1]])
