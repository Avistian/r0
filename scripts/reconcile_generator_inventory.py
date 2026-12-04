"""Rebuild complete inventory accounting without inferring semantic acceptance."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/research/issue-30-reconciliation"
OWNERS = {
    "REQUIRED_28": [28],
    "SPEC_REQUIREMENT_ANCHOR": [28, 29, 30],
    "INTERFACE_30": [30],
    "INTERFACE_29_30": [29, 30],
    "UNDISCLOSED": [28, 30],
    "OUTSIDE_28": [30],
    "SHARED_27_28": [27, 28],
    "INTERFACE_39": [39],
    "INTERFACE_30_39": [30, 39],
}
PFN = {
    "PFN.function.03": [
        (158, "Authored Gamma innovation scales; selected source shapes unknown."),
        (162, "Separate original-PFN Gaussian initializer; source RNG adapted."),
    ],
    "PFN.function.05": [
        (146, "Authored affine Beta differs from pinned integer-bin conversion."),
        (160, "Separate pinned integer-bin law; selected prior/grid mixture UNKNOWN."),
    ],
    "PFN.function.06": [
        (146, "Authored affine Beta differs from pinned integer-bin conversion."),
        (160, "Separate pinned integer-bin law; selected prior/grid mixture UNKNOWN."),
    ],
    "PFN.function.07": [
        (149, "Authored Beta dropout rate, generic edge masks."),
        (162, "First weight exempt, every bias masked, inverse-keep scale; no .99 clip."),
    ],
    "PFN.function.08": [
        (158, "Gamma innovation-scale capability; authored shape, selected law UNKNOWN.")
    ],
}


def build() -> dict[str, str]:
    inventory: list[dict[str, Any]] = []
    inputs: dict[str, str] = {}
    for path in sorted((ROOT / "docs/research").glob("0028-source-options-*.json")):
        inventory.extend(json.loads(path.read_text()))
        inputs[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    ids = [row["id"] for row in inventory]
    if len(ids) != 723 or len(set(ids)) != 723:
        raise ValueError("inventory must retain exactly 723 distinct source records")
    tree = {
        row["id"]: row
        for row in json.loads((OUT / "main-tree-baseline.json").read_text())["records"]
    }
    proposed = {
        row["id"]: row
        for row in json.loads((OUT / "tree-proposal-159.json").read_text())["records"]
    }
    # Navigation and component claims are retained snapshots at the named commits.
    # Later documentation edits must not rewrite this historical qualification.
    pointers: dict[str, list[str]] = {identity: [] for identity in ids}
    snapshots = sorted(OUT.glob("navigation-*.json"))
    seen: set[str] = set()
    for path in snapshots:
        part = json.loads(path.read_text())
        if set(part) - set(ids) or set(part) & seen:
            raise ValueError("navigation snapshot has unknown or duplicate IDs")
        seen.update(part)
        pointers.update(part)
    snapshots += [OUT / "main-tree-baseline.json", OUT / "tree-proposal-159.json"]
    scoped_ids: set[str] = set()
    claim_packets = sorted(OUT.glob("semantic-claims-*.json"))
    for path in claim_packets:
        packet = json.loads(path.read_text())
        if packet["integration_status"] != "PROPOSED_EVIDENCE":
            raise ValueError("retained claim packet must not silently promote integration status")
        for claim in packet["payload"]["claims"]:
            if (
                claim["id"] not in ids
                or claim["inventory_row_complete"] is not False
                or claim["claim_status"] != "VERIFIED_WITHIN_SCOPE"
                or not claim["remaining"]
            ):
                raise ValueError(
                    "semantic claims require known IDs, explicit scope and incomplete rows"
                )
            scoped_ids.add(claim["id"])
    snapshots += claim_packets + [OUT / "record-partition.json"]
    records: list[dict[str, Any]] = []
    for original in inventory:
        identity = original["id"]
        undisclosed = original["disposition"] == "UNDISCLOSED"
        row: dict[str, Any] = {
            "id": identity,
            "requirement": original["option"],
            "disposition": original["disposition"],
            "owners": OWNERS[original["disposition"]],
            "semantic_review": "UNKNOWN_SOURCE_LAW" if undisclosed else "REVIEW_REQUIRED",
            "source_acceptance": "UNKNOWN" if undisclosed else "NOT_VERIFIED",
            "final_acceptance": "PENDING",
            "action": "QUALIFY_EXPLICIT_ADAPTATION"
            if undisclosed
            else "RECONCILE_EXACT_REQUIREMENT",
            "navigation_only": pointers[identity],
        }
        if identity in scoped_ids and not undisclosed:
            row["semantic_review"] = "SCOPED_EVIDENCE_PROPOSED"
        if identity in tree:
            row["main_documented_component"] = tree[identity]
        if identity in proposed:
            row["proposed_tree_component"] = {
                "pr": 159,
                "commit": "eec730868ca092cf4f7152fd5a88a89f157e063a",
                "disposition": proposed[identity],
            }
        if identity in PFN:
            row["proposed_pfn_components"] = [
                {"pr": pr, "qualification": qualification} for pr, qualification in PFN[identity]
            ]
        records.append(row)
    files: dict[str, str] = {}
    partition = json.loads((OUT / "record-partition.json").read_text())
    partition_ids = [identity for chunk in partition.values() for identity in chunk]
    if len(partition_ids) != len(ids) or set(partition_ids) != set(ids):
        raise ValueError("frozen record partition must contain every inventory ID exactly once")
    by_id = {row["id"]: row for row in records}
    for name, identities in partition.items():
        body = json.dumps([by_id[identity] for identity in identities], indent=2) + "\n"
        if len(body.encode()) > 20000:
            raise ValueError(
                "updated record chunk exceeds size policy; explicitly repartition that chunk"
            )
        files[name] = body
    summary = {
        "version": "generator-inventory-reconciliation-v1",
        "implementation_baseline": "4a5083cb604c0276b1cf0eb6a2ada02cc152f577",
        "records": len(records),
        "original_inventory_sha256": inputs,
        "retained_snapshot_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in snapshots
        },
        "dispositions": dict(Counter(row["disposition"] for row in records)),
        "semantic_review": dict(Counter(row["semantic_review"] for row in records)),
        "main_documented_tree_mappings": len(tree),
        "proposed_tree_mappings": len(proposed),
        "records_with_navigation_pointers": sum(bool(row["navigation_only"]) for row in records),
        "final_acceptance": {"PENDING": len(records)},
        "scoped_semantic_claim_ids": sorted(scoped_ids),
        "qualification": (
            "Complete accounting only; navigation and component mappings "
            "are not semantic acceptance."
        ),
        "record_files": list(files),
    }
    files["summary.json"] = json.dumps(summary, indent=2) + "\n"
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    files = build()
    expected = set(files) - {"summary.json"}
    existing = {p.name for p in OUT.glob("records-*.json")}
    if args.check:
        if expected != existing or any(
            (OUT / name).read_text() != body for name, body in files.items()
        ):
            raise ValueError("retained reconciliation differs from its inventory/evidence inputs")
        print(
            "723 distinct records preserved; semantic acceptance remains pending; "
            "pointers are navigation only"
        )
    else:
        for name in existing - expected:
            (OUT / name).unlink()
        for name, body in files.items():
            (OUT / name).write_text(body)


if __name__ == "__main__":
    main()
