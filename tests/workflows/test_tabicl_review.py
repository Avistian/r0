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
