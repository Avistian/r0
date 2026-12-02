"""The committed Beta contract summary is current, complete and small.

Numbers are compared with a relative tolerance of 1e-9 rather than bit equality: the
same seed and engine replay exactly, but libm `exp`/`log` inside NumPy's Gamma sampler
may differ by an ulp between CPU architectures. `git_head` is not compared; rerun
`scripts/write_verification_summary.py` whenever the contracts or the sampler change.
"""

import json
from typing import Any, cast

import pytest
from beta_law_contracts import CONTRACTS, ROOT, load, summarize

SUMMARY = ROOT / "docs/verification/laws/network-beta-prior-v1.summary.json"
MAX_BYTES = 20 * 1024


def committed() -> dict[str, Any]:
    return json.loads(SUMMARY.read_text())


def test_committed_summary_is_a_small_pass_over_every_contract():
    summary = committed()
    assert SUMMARY.stat().st_size < MAX_BYTES
    assert summary["schema_version"] == 1
    assert len(summary["git_head"]) == 40
    assert "write_verification_summary.py" in summary["command"]
    assert summary["status"] == "PASS"
    assert set(summary["contracts"]) == {load(path)["id"] for path in CONTRACTS}
    for path in CONTRACTS:
        contract = load(path)
        result = summary["contracts"][contract["id"]]
        assert result["status"] == "PASS"
        assert result["contract"] == path.relative_to(ROOT).as_posix()
        assert (summary["n"], summary["seed"], summary["engine"]) == (
            contract["n"],
            contract["seed"],
            contract["engine"],
        )
        assert {"mean", "variance", "range", "ks"} <= set(result["checks"])
        assert all(check["passed"] for check in result["checks"].values())
    json.dumps(summary, allow_nan=False)


def assert_agrees(fresh: Any, stored: Any, where: str) -> None:
    if isinstance(fresh, dict):
        assert isinstance(stored, dict), where
        fresh_items, stored_items = cast(dict[str, Any], fresh), cast(dict[str, Any], stored)
        assert set(fresh_items) == set(stored_items), where
        for key, value in fresh_items.items():
            assert_agrees(value, stored_items[key], f"{where}.{key}")
    elif isinstance(fresh, float):
        assert stored == pytest.approx(fresh, rel=1e-9, abs=1e-15), where
    else:
        assert stored == fresh, where


def test_fresh_run_reproduces_committed_numbers():
    stored = committed()
    fresh = summarize()
    assert_agrees(fresh, {key: stored[key] for key in fresh}, "summary")
