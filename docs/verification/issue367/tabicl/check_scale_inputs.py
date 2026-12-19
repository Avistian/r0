"""Exercise the feature provenance, response routing and binary archive checks offline."""

import argparse
import json
import os
import sys
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scale_regression as reg
from official_reference import no_network


def refuse(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError("alteration accepted")


def permutations():
    # Five equally varying, indistinguishable support columns with different origins.
    # A random choice of columns must be invariant to changes in the questions.
    row = dict(address=3794536, shape="ordinary", arm="history", operation="narrow")
    x = np.tile(np.arange(4096, dtype=np.float32)[:, None], (1, 5))
    cats = np.array([1, 0, 1, 1, 0], dtype=bool)
    expected = np.random.default_rng([36752, row["address"]]).permutation(5)[:4]
    typed = "".join("C" if cats[k] else "N" for k in expected)
    assert reg.positions(row, x, x[:, expected], cats) == typed
    x[3072:] = np.random.default_rng(411).normal(size=(1024, 5))
    assert reg.positions(row, x, x[:, expected], cats) == typed
    for op in ("quantized", "tail", "noisy", "masked", "unmasked", "curved", "native"):
        q = dict(row, operation=op)
        assert reg.positions(q, x, x.copy(), cats) == "CNCCN"
        refuse(reg.positions, q, x, x[:, :4], cats)
    for op in ("quantized", "masked"):
        q = dict(row, operation=op)
        refuse(reg.positions, q, x[:, :4], x[:, [1, 0, 2, 3]], cats[:4])
    native = dict(row, operation="native", arm="native")
    assert reg.positions(native, x[:, :4], x[:, :4], cats[:4]) == "CNCC"
    print("verified tied columns and rejected unresolved permutations")


def routing(rows, arm, block, library):
    reg.routed(rows, arm, block)
    for key, value in (
        ("family", "bogus"),
        ("setting", 999),
        ("requested_classes", 999),
        ("address", -1),
    ):
        altered = deepcopy(rows)
        altered[0][key] = value
        refuse(reg.routed, altered, arm, block)
    if arm == "nine-wide":
        altered = deepcopy(rows)
        altered[0]["operation"] = "unknown"
        refuse(reg.routed, altered, arm, block)
        altered = deepcopy(rows)
        record = next(
            r
            for r in altered
            if r["operation"] == "curved" and r["task"] == "regression" and r["shape"] == "ordinary"
        )
        record["signal"] = 1e6
        refuse(reg.routed, altered, arm, block)
    reg.ranked(rows, arm, library)
    changed = deepcopy(rows)
    if arm == "native":
        changed[0]["selected"] = not changed[0]["selected"]
    else:
        for selected in (False, True):
            i = next(
                i
                for i, r in enumerate(rows)
                if r["task"] == "regression"
                and r["accepted"]
                and r["selected"] == selected
                and r["shape"] == "ordinary"
            )
            changed[i]["selected"] = not selected
    refuse(reg.ranked, changed, arm, library)
    print("verified routing and rejected changed parameters and assignments", arm)


def regression(args):
    if sys.flags.ignore_environment or os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("require PYTHONHASHSEED=0")
    reg.torch.set_num_threads(1)
    reg.p.upstream.install(args.upstream.resolve())
    from tabicl.prior._graph_scm import GraphSCM

    monitor = reg.provenance.Origin(GraphSCM)
    with TemporaryDirectory() as tmp:
        home = Path(tmp)
        _, _, used = reg.surplus(args.pool, home)
        pins = json.loads(reg.a.checked(reg.PINS, reg.EXPECTED))
        for arm, blocks in reg.NEW.items():
            for block in blocks:
                plan = reg.p.plan(arm, block)
                ids = {r["address"] for r in plan}
                assert len(ids) == len(plan)
                assert not ids & used
                used.update(ids)
            folder = args.pool / arm
            publication = json.loads(reg.a.checked(folder / "pool/published.json", pins[arm]))
            plan = json.loads(reg.a.checked(folder / "plan.json", publication["plan"]))
            first = plan["blocks"][0]
            block = folder / first["path"]
            info = json.loads(reg.a.checked(block / "receipt.json", first["sha256"]))
            ledger = reg.a.checked(block / "ledger.jsonl", info["ledger_sha256"])
            rows = list(map(json.loads, ledger.splitlines()))
            routing(rows, arm, info["block"], args.library)
            taken = set()
            for entry in rows:
                mode = entry["operation"]
                if not entry["selected"] or entry["task"] != "regression" or mode in taken:
                    continue
                row = dict(entry, arm=arm, block=info["block"])
                path = block / "payloads" / (row["identity"] + ".npz")
                actual = reg.reconstruct(row, path, home, monitor)
                assert len(actual) == row["active"]
                assert "?" not in actual
                if not taken:
                    refuse(reg.reconstruct, dict(row, sha256="0" * 64), path, home, monitor)
                taken.add(mode)
            assert taken
            print(arm, sorted(taken))


def binary(args):
    import scale_measure as m

    found = set()
    for k, folder in enumerate(args.pilot):
        path = folder / "selection.jsonl"
        pin = m.mt.sha(path.read_bytes())
        header, jobs = m.intake(folder, pin)
        assert header["pilot"]
        assert len(jobs) == 4
        assert (header["part"], header["parts"]) == (k, 2)
        refuse(m.intake, folder, "0" * 64)
        with TemporaryDirectory() as d:
            scratch = Path(d)
            (scratch / "ready").mkdir()
            for row in jobs:
                home = folder / "ready" / (row["identity"] + ".npz")
                rec = m.binary(folder, row)
                assert rec["arm"] == ("rare" if k else "supplement")
                base = rec["base"]
                assert not m.bank.exclusion(base)
                assert base["minority"] == row["minority"]
                assert m.draw.base_observation(folder, row) == base
                found.add(base["selection_sha256"])
                refuse(m.binary, folder, dict(row, minority=0))
                before = m.mt.decode(home.read_bytes()).view
                assert len(before.context_targets) == 3072
                assert len(before.query_ids) == 1024
                counts = [before.context_targets.count(c) for c in before.classes]
                assert min(counts) == base["minority"]
                assert min(counts) // 4 >= 8
                (scratch / "ready" / home.name).write_bytes(home.read_bytes())
            lines = path.read_bytes().splitlines()
            for changed in [
                lines[:-1],
                lines + [lines[-1]],
                lines[:1] + lines[2:],
                lines[:1] + [lines[2], lines[1]] + lines[3:],
            ]:
                raw = b"\n".join(changed) + b"\n"
                (scratch / path.name).write_bytes(raw)
                refuse(m.intake, scratch, m.mt.sha(raw))
    assert len(found) == 8
    print("verified eight binary profiles and rejected altered counts and ledgers")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("requires Python assertions")
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    raw = sub.add_parser("regression")
    for key in ("pool", "library", "upstream"):
        raw.add_argument("--" + key, type=Path, required=True)
    sub.add_parser("binary").add_argument("--pilot", nargs=2, type=Path, required=True)
    args = parser.parse_args()
    permutations()
    if args.action == "binary":
        binary(args)
    else:
        regression(args)
