"""Exercise the independent replay against the original signed collection and deliberate swaps."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import scale_audit
import scale_views as fresh
from check_scale_draw import reject, require
from context_inputs import digest
from mixture367 import context_training, modal_reference, typed_schedule
from official_reference import no_network


def check_swap(old, index):
    # Keep both the slots and the aggregate imbalance counts. Only the pairing changes.
    slots = fresh.strata(old, index)
    rare = next(i for i, r in enumerate(index) if slots.get(r["slot"]) is True)
    ordinary = next(i for i, r in enumerate(index) if slots.get(r["slot"]) is False)
    swapped = index.copy()
    for i, j in ((rare, ordinary), (ordinary, rare)):
        swapped[i] = dict(index[j], slot=index[i]["slot"])
    reject("imbalance", fresh.equal_strata, old, index, old, swapped)
    print(
        "verified all 2,950 original binary graph positions and refused a cross-group swap",
        flush=True,
    )


def save(path, data):
    path.write_text(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False))


def check_completion():
    names = sorted(fresh.replacement.CONDITIONS)
    census = {k: {"status": "complete"} for k in names}
    require(scale_audit.complete(census, False) == set(names))
    reject("omit", scale_audit.complete, census, True)
    for k in names:
        for state in ("interrupted", "absent", "refused"):
            altered = dict(census, **{k: {"status": state}})
            reject("incomplete", scale_audit.complete, altered, False)
            if "-varied-" in k:
                require(scale_audit.complete(altered, True) == set(names) - {k})
            else:
                reject("incomplete", scale_audit.complete, altered, True)
    linked = {"linked_readonly_archive": True}
    scale_audit.history.check_upload({}, {})
    scale_audit.history.check_upload(linked, linked)
    reject("archive", scale_audit.history.check_upload, linked, {})
    print("verified incomplete pairs, complete-pair omission and both archive modes")


def check_proof(pool, index, alternate):
    decision = pool / "decision.json"
    seal = dict(
        eligible=True,
        diagnostic_only=True,
        original=digest(index),
        index=digest(alternate),
        counts=dict(new=dict(violations=[])),
    )
    for change in (
        dict(eligible=False),
        dict(counts={"new": {"violations": ["binary"]}}),
        dict(diagnostic_only=False),
        dict(original="1" * 64),
    ):
        data = dict(seal, **change)
        save(decision, data)
        reject("unapproved", fresh.approved, pool, decision, digest(data))
    save(decision, seal)
    reject("unmatched", fresh.approved, pool, decision, "0" * 64)
    save(pool / "index.json", alternate[::-1])
    reject("unmatched", fresh.approved, pool, decision, digest(seal))
    save(pool / "index.json", alternate)
    require(fresh.approved(pool, decision, digest(seal)) == alternate)
    print("verified sealed decision, index and eligibility", flush=True)


def check_schedules(root, pool):
    old = root / "repeat/selected/search-repeat"
    index = fresh.stock.read(old / "index.json", fresh.stock.SELECTED)
    check_swap(old, index)
    # Use fake identities to test schedule equivalence before any replacement is available.
    alt = [dict(row, **{k: digest(["new", row[k]]) for k in typed_schedule.KEYS}) for row in index]
    check_proof(pool, index, alt)
    (pool / "monitors.json").write_bytes((old / "monitors.json").read_bytes())
    for seed, letter in context_training.LETTERS.items():
        parent = root.parent / ("paper-v2-search-repeat-" + letter)
        while (parent / "continuation").is_dir():
            parent = parent / "continuation"
        original = fresh.stock.read(
            parent / "schedule.json", context_training.PINS[seed]["schedule"]
        )
        spec = dict(modal_reference.spec("v2-search-repeat-" + letter), graph_index=digest(alt))
        expected = typed_schedule.original_manifest(pool, spec, 0)
        checked = fresh.replace(original, index, alt)
        require(expected == checked)
        reject("overlap", fresh.replace, original, index, index)
        changed = alt.copy()
        changed[0] = dict(alt[0], classes=alt[0]["classes"] + 1)
        reject("slot", fresh.replace, original, index, changed)
        for row in (index[33], alt[2], original["validation"][0]):
            changed[0] = dict(alt[0], source_sha256=row["source_sha256"])
            reject("overlap", fresh.replace, original, index, changed)
        wrong = alt.copy()
        wrong[0], wrong[1] = wrong[1], wrong[0]
        reject("slot", fresh.replace, original, index, wrong)
        print(seed, len(checked["training"]), digest(checked), flush=True)


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    check_completion()
    with TemporaryDirectory() as work:
        check_schedules(parser.parse_args().root, Path(work))
