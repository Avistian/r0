"""Exercise population, prefix and assignment guards against the original signed selection."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import matched_coverage as coverage
import scale_candidates as cat
import scale_draw as study
import scale_freeze as selection
from official_reference import no_network


def require(ok):
    if not ok:
        raise AssertionError("different source or allocation control")


def reject(message, fn, *args):
    try:
        fn(*args)
    except ValueError as exc:
        if message in str(exc):
            return
        raise
    raise AssertionError(f"accepted invalid {message}")


def check_old(root):
    old = cat.legacy(root)
    require(len(old.sources) == 29833 and len(old.reserve) == 480)
    require(
        Counter(s.base.arm for s in old.sources if s.base.kept)
        == {"equal-weight": 492, "history": 163, "nine-wide": 112, "native": 92}
    )
    require(
        selection.physical(root, {"old": old.first})["old"]
        == dict(blend=4360, more=4113, pair=4370, search=3346, typed=7829, corrected=0)
    )
    require([i.key for i in old.first] == [s.choose(6).key for s in old.selected])
    profile = coverage.profile(old.first)
    require(
        [profile["tasks"][t]["useful"] for t in ("binary", "multiclass", "regression")]
        == [2926, 3316, 3305]
    )
    require(
        [
            profile["counts"][t]
            for t in ("typed", "missing", "wide", "imbalanced", "simple", "two_levels")
        ]
        == [7197, 1115, 861, 1717, 0, 0]
    )
    rows = cat.leftover(old)
    first = {r.obs["source_sha256"] for r in old.first}
    require(len(rows) == 19833 and not first & {s.base.obs["source_sha256"] for s in rows})
    require(len({s.base.key for s in rows + old.selected}) == 29833)
    print("verified original selection and physical ownership", flush=True)
    reject("overlap", cat.append, old, [old.selected])
    reject("overlap", cat.append, old, [[rows[0]]])
    for key in cat.identifiers(rows[0]):
        reject("protected", cat.append, old, [], {key})
    return old


def check_order():
    # A failure to reach the aim after all blocks were used is permitted.
    allowed = {
        "history": [(110, False), (112, True), (114, False)],
        "native": [(117, False)],
        "nine-wide": [(111, True), (113, True), (115, True)],
    }
    cat.verify_prefix(allowed)
    for wrong in (
        [(110, False)],
        [(110, True), (114, False)],
        [(110, True), (112, True)],
        [(110, False), (112, False), (114, False)],
        [(110, True), (112, True), (116, False)],
    ):
        reject("prefix", cat.verify_prefix, dict(allowed, history=wrong))
    reject("prefix", cat.verify_prefix, dict(allowed, native=[]))
    print("checked gaps, premature stopping and unnecessary additions", flush=True)


def check_origins():
    supplied = dict(
        arm="native",
        address=111,
        block=117,
        mask="CN",
        active=2,
        task_type="regression",
        source_sha256="1" * 64,
        identity="2" * 64,
        sha256="3" * 64,
    )
    info = dict(
        arm="native",
        pilot=None,
        hash_seed=0,
        pins=cat.measure.reg.EXPECTED,
        programs=cat.measure.reg.code(),
        rows=1,
    )
    transformed = dict(source_sha256=supplied["source_sha256"], identity="4" * 64, sha256="5" * 64)
    record = dict(
        arm="native", address=111, source=supplied["source_sha256"], kept=[0, 1], base=transformed
    )
    with TemporaryDirectory() as home:
        path = Path(home) / "origins.jsonl"
        path.write_text(json.dumps(info) + "\n" + json.dumps(supplied) + "\n")
        proofs = ("native-117", path, cat.stock.sha(path.read_bytes()))
        found = cat.regression_origins(*proofs, [record])
        require(found == {"1" * 64: ("2" * 64, (0, 1), "4" * 64, "5" * 64)})
        for bad in (
            dict(address=112),
            dict(source="7" * 64),
            dict(base=dict(transformed, identity=supplied["identity"])),
        ):
            reject("regression", cat.regression_origins, *proofs, [dict(record, **bad)])
        reject("origin", cat.regression_origins, "native-118", *proofs[1:], [record])
    print("verified original and transformed identities", flush=True)


def check_pairs(old):
    groups = cat.design.split_sources(old.sources)
    choices = study.select(groups)
    require(Counter(i.key for i in choices) == Counter(i.key for i in old.first))
    study.same_choice(choices, old.first)
    item = next(s for s in old.selected if s.changed is not None)
    require(item.base.key == item.changed.key)
    reject("membership", study.same_choice, [item.base], [item.changed])
    reject("membership", study.same_choice, [item.base], [item.base, item.base])
    require(len(study.quotas()) == 51)
    graph = [r for r in old.first if study.cell(r)[:2] == ("common", 2)]
    rare = next(r for r in graph if r.imbalanced)
    normal = next(r for r in graph if not r.imbalanced)
    reject("cell", study.check_slot, rare, normal)
    graph = [r for r in graph if r.imbalanced][:8]
    reject("size", study.assign, graph, graph[1:])
    reject("duplicate", study.assign, graph, [*graph[:-1], graph[0]])
    with patch.object(study.design, "match", return_value=[graph[0]] * len(graph)):
        reject("membership", study.assign, graph, graph[::-1])
    rows = study.allocate(old.first, choices[::-1])
    require(
        len(rows) == 10000
        and all(
            a.key == b.key
            or cat.design.coordinates([a]).tolist() == cat.design.coordinates([b]).tolist()
            for a, b in zip(rows, old.first, strict=True)
        )
    )
    reject("original", study.verify, old, rows, set())
    reject("binary", cat.inventory, old, {"surplus": []}, set())
    print(
        "verified selection, 51 exact groups, matching and refusal of the original bank", flush=True
    )


if __name__ == "__main__":
    sys.addaudithook(no_network)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()
    check_origins()
    former = check_old(args.root)
    check_order()
    check_pairs(former)
