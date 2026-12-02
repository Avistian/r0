"""Historical ledger input snapshots survive later documentation integration."""

import importlib.util
import json
import shutil
from pathlib import Path
from typing import Any, cast

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(tmp_path: Path):
    spec = importlib.util.spec_from_file_location(
        "inventory_reconciliation", ROOT / "scripts/reconcile_generator_inventory.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = cast(Any, importlib.util.module_from_spec(spec))
    spec.loader.exec_module(module)
    research = tmp_path / "docs/research"
    research.mkdir(parents=True)
    for path in (ROOT / "docs/research").glob("0028-source-options-*.json"):
        shutil.copyfile(path, research / path.name)
    shutil.copytree(
        ROOT / "docs/research/issue-30-reconciliation", research / "issue-30-reconciliation"
    )
    module.ROOT = tmp_path
    module.OUT = research / "issue-30-reconciliation"
    return module


def test_later_docs_and_tree_crosswalk_do_not_rewrite_baseline(tmp_path: Path) -> None:
    module = load(tmp_path)
    before = module.build()
    (tmp_path / "docs/research/0028-tree-delivery-crosswalk.json").write_text(
        '{"records": [{"id": "new-tree-claim", "final_acceptance": "COMPLETE"}]}'
    )
    (tmp_path / "docs/issue-28-new-audit.md").write_text("P1.root.01 new unrelated claim\n")
    assert module.build() == before
    assert all((module.OUT / name).read_text() == body for name, body in before.items())


def test_changed_original_inventory_is_not_silently_accepted(tmp_path: Path) -> None:
    module = load(tmp_path)
    path = tmp_path / "docs/research/0028-source-options-01.json"
    rows = json.loads(path.read_text())
    rows[1]["id"] = rows[0]["id"]
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="723 distinct"):
        module.build()


def test_scoped_claim_cannot_silently_complete_an_inventory_row(tmp_path: Path) -> None:
    module = load(tmp_path)
    path = module.OUT / "semantic-claims-171.json"
    packet = json.loads(path.read_text())
    packet["payload"]["claims"][0]["inventory_row_complete"] = True
    path.write_text(json.dumps(packet))
    with pytest.raises(ValueError, match="incomplete rows"):
        module.build()


def test_frozen_chunk_partition_does_not_allow_duplicate_ids(tmp_path: Path) -> None:
    module = load(tmp_path)
    path = module.OUT / "record-partition.json"
    partition = json.loads(path.read_text())
    first = next(iter(partition.values()))
    first[1] = first[0]
    path.write_text(json.dumps(partition))
    with pytest.raises(ValueError, match="every inventory ID"):
        module.build()
