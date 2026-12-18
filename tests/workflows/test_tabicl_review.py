"""The offline experiment review must distinguish marked and recovered categories."""

import json
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def review(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    docs = Path(__file__).parents[2] / "docs/verification/issue367/tabicl"
    monkeypatch.setattr(sys, "path", [str(docs), *sys.path])
    return import_module("review_model")


def test_review_links_aggregate_training_inputs_and_real_scores(
    review: ModuleType, tmp_path: Path
) -> None:
    out = tmp_path / "report.html"
    review.build(review.HERE, 10000, out)
    page = out.read_text()
    report = json.loads(
        page.split('<script id="data" type="application/json">')[1].split("</script>")[0]
    )
    assert report["population"]["original_categories"] == 203857
    assert report["population"]["mixtures"]["history-nine"] == {
        "tables": 20000,
        "binary": 2032,
        "features": 696772,
        "declared": 0,
        "generated": 278249,
    }
    assert report["population"]["fresh"]["tables"] == 384
    assert report["population"]["fresh"]["declared"] == 3532
    assert report["population"]["fresh"]["binary"] == 128
    assert report["raw"]["released"]["multiclass"]["accuracy"] > 0.9
    assert len(report["files"]["graph-fresh.json"]) == 64
    for marker in ("query_ids", "query_targets", "__AUDITS__", "__RESULTS__", "fetch("):
        assert marker not in page
    assert '<script src="' not in page


def test_review_rejects_mismatched_training_order_and_monitor(
    review: ModuleType, tmp_path: Path
) -> None:
    for name in ("category-origins-mixtures", "graph-fresh-study", "development-control"):
        folder = tmp_path / name
        folder.mkdir()
        for src in review.HERE.glob("*.json"):
            if src.stem == name:
                data = json.loads(src.read_bytes())
                if name == "category-origins-mixtures":
                    data["exposures"]["a"]["training_order"] = "different"
                elif name == "graph-fresh-study":
                    data["training"] = "different"
                else:
                    data["sources"]["10000"] = "different"
                (folder / src.name).write_text(json.dumps(data))
            else:
                (folder / src.name).symlink_to(src)
        with pytest.raises(ValueError, match="different"):
            review.build(folder, 10000, tmp_path / "bad.html")
        assert not (tmp_path / "bad.html").exists()


def test_report_preserves_source_comparison_and_minority_slice(
    review: ModuleType, tmp_path: Path
) -> None:
    out = tmp_path / "study.html"
    review.build(review.HERE, 10000, out)
    report = json.loads(
        out.read_text().split('<script id="data" type="application/json">')[1].split("</script>")[0]
    )
    screen = report["screen"]
    assert screen["chosen"] == []
    a = screen["effects"]["native45"]
    assert a["macro"]["interval"] == pytest.approx([-0.00504, 0.00380], abs=1e-5)
    assert a["binary"]["gain"] == pytest.approx(0.00270, abs=1e-5)
    assert screen["effects"]["history-nine"]["macro"]["gain"] < 0
    assert a["binary"]["interval"] == pytest.approx([0.00012533, 0.00547321])
    assert screen["binary"]["both"]["datasets"] == 11
    assert len(screen["real"]["native45"]) == 2
    assert screen["panel"]["history-nine"][0]["macro"] > screen["panel"]["10000"][0]["macro"]
    assert screen["binary"]["both"]["scores"]["10000"]["ap"][0] > 0
    assert "screen-mixtures.json" in report["files"]
    assert "binary-transfer-base.json" in report["files"]
    for name in ("screen-mixtures", "paper-native45-effect", "binary-transfer-base"):
        folder = tmp_path / name
        folder.mkdir()
        for src in review.HERE.glob("*.json"):
            if src.stem != name:
                (folder / src.name).symlink_to(src)
                continue
            data = json.loads(src.read_bytes())
            if name == "screen-mixtures":
                data["effects"]["history-nine"]["10000"]["per_seed"][0] *= -1
            elif name == "paper-native45-effect":
                data["conditions"]["native45"]["real"]["paper-v2-native45-a"]["macro"] += 0.1
            else:
                data["reports"]["paper-v2-10000-b"] = "different"
            (folder / src.name).write_text(json.dumps(data))
        with pytest.raises(ValueError, match="different|unexpected"):
            review.build(folder, 10000, tmp_path / "bad.html")
        assert not (tmp_path / "bad.html").exists()
