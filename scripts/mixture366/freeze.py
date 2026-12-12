"""Freeze implementation hashes, conditional law checks and the bounded compatibility matrix."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from report import LIMITS, PROFILES, gates
from upstream import ARCHIVE, PIN

from r0.modules.generation import TrainingMixture

ROOT = Path(__file__).resolve().parents[2]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def laws():
    # Separate address panel. Simultaneous 95% Hoeffding bounds for 4 widths x 9 classes.
    plan = TrainingMixture("reference", seed=36691)
    counts = Counter()
    for i in range(54000):
        p = plan.proposal(i)
        if p.classes:
            counts[p.width, p.classes] += 1
    n = 9000
    bound = math.sqrt(math.log(2 * 36 / 0.05) / (2 * n))
    delta = max(abs(counts[w, k] / n - 1 / 9) for w in (8, 16, 32, 64) for k in range(2, 11))
    if sum(counts.values()) != 36000 or delta + bound > 0.03:
        raise ValueError("classification law outside tolerance")
    # Check every family x shape x task against the integer allocation, independently of order.
    for name in PROFILES:
        plan = TrainingMixture(name, seed=36692)
        draws = [plan.proposal(i) for i in range(12 * sum(plan.weights.values()))]
        actual = Counter((p.family, p.width, bool(p.classes)) for p in draws)
        expected = {
            (f, w, c): count * (2 if c else 1)
            for f, count in plan.weights.items()
            for w in (8, 16, 32, 64)
            for c in (False, True)
        }
        if actual != expected:
            raise ValueError("composition drift")
    return dict(
        seed=36691,
        allocation_seed=36692,
        n_per_width=n,
        counts={str(w): [counts[w, k] for k in range(2, 11)] for w in (8, 16, 32, 64)},
        max_deviation=delta,
        simultaneous_half_width=bound,
        tolerance=0.03,
    )


def boundaries():
    s = dict(scored=1000, clf=100, clf_pass=90, weak=3)
    support = dict(classification=dict(coverage=0.85), regression=dict(coverage=0.8))
    if set(gates(s, support).values()) != {"PASS"}:
        raise ValueError("inclusive thresholds")
    for change in (dict(scored=999), dict(clf_pass=89), dict(weak=4)):
        if list(gates(s | change, support).values()).count("HOLD") != 1:
            raise ValueError("invalid boundary decision")
    for task in support:
        if gates(s, support | {task: dict(coverage=LIMITS[task] - 0.00001)})[task] != "HOLD":
            raise ValueError("invalid coverage decision")


def matrix(out):
    folder = ROOT / "docs/research/issue-28-30-semantic-coverage"
    scopes = {}
    for file in sorted(folder.glob("scopes-*.json")):
        scopes.update(json.loads(file.read_bytes()))
    rows = []
    for file in sorted(folder.glob("options-*.csv")):
        with file.open() as f:
            for option in csv.DictReader(f):
                scope = scopes[option["scope_group"]]
                rows.append(
                    dict(
                        **option,
                        scope=scope,
                        disclosure="UNDISCLOSED"
                        if option["status"] == "source_undisclosed"
                        else "see source and scope",
                        explorer="UNKNOWN",
                        downstream="NOT_MEASURED",
                        mixture_composition="NOT_RUN",
                        joint_law="UNKNOWN",
                        owner=scope.get("next_owner", "#36"),
                    )
                )
    if len({r["id"] for r in rows}) != 723:
        raise ValueError("source inventory drift")
    with (out / "sources.jsonl").open("x") as f:
        for r in rows:
            print(json.dumps(r, sort_keys=True), file=f)
    return digest((out / "sources.jsonl").read_bytes())


def replay(out):
    for r in json.loads((out / "cards.json").read_text()):
        plan = TrainingMixture(r["profile"])
        try:
            draw = plan.draw(r["address"])
        except Exception as exc:
            if r.get("error") != f"{type(exc).__name__}: {exc}":
                raise
        else:
            if draw.identity != r["identity"] or draw.reason != r["reason"]:
                raise ValueError(f"replay drift {r['address']}")


def freeze(out):
    boundaries()
    replay(out)
    code = [
        "src/r0/modules/generation/lib/training_mixture.py",
        "src/r0/modules/generation/lib/mixture_table.py",
        "src/r0/modules/priors/lib/tabicl_filter.py",
        "scripts/mixture366/upstream.py",
        "scripts/mixture366/measure.py",
        "scripts/mixture366/produce.py",
    ]
    profiles = {}
    for name in (*PROFILES, "i2"):
        plan = TrainingMixture(
            "reference" if name == "i2" else name,
            core="official" if name in ("reference", "diverse") else "reconstructed",
        )
        profiles[name] = dict(weights=plan.weights, recipe=plan.identity, core=plan.core)
    doc = dict(
        version="366-v1",
        base="d8ca621a25dee7c49a1e872f46c759ece57f1d37",
        files={p: digest((ROOT / p).read_bytes()) for p in code},
        upstream=PIN,
        archive=ARCHIVE,
        packages={p: version(p) for p in ("numpy", "torch", "scikit-learn", "lightgbm", "scipy")},
        seed=366,
        rows=1024,
        context=614,
        width_cycle=[8, 16, 32, 64],
        regression="address % 3 == 0",
        classes="r0 uniform 2..10, upstream max 10",
        profiles=profiles,
        upstream_seed="3660000 + address + offset",
        offsets=dict(reference=0, diverse=1200, anchor=2400),
        held_out=["all width 128", "fitted-tree/gbdt x 4096 rows", "tree/soft x 4096 rows"],
        filter="context only, ExtraTreesRegressor 25 bootstrap depth 6 seed 1, TabICL OOB test",
        source_matrix_sha256=matrix(out),
        law_checks=laws(),
        limits=LIMITS,
    )
    doc["sha256"] = digest(json.dumps(doc, sort_keys=True).encode())
    (out / "manifest.json").write_text(json.dumps(doc, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    freeze(parser.parse_args().out)
