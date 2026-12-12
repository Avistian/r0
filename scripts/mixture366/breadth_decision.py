"""Use only synthetic findings from the new panels to decide the challenger handoff."""

import argparse
import json
from pathlib import Path

import numpy as np
from breadth_audit import FRESH
from breadth_screen import TASKS
from confirm import digest
from robust_report import save

RULE = dict(
    classification_gain=0.05,
    regression_gain=-0.03,
    primary=[0.85, 0.80],
    lower=[0.85, 0.80],
    et=0.9,
    weak=0.03,
    delivered=1000,
    priority=["delivery", "minimum support margin", "classification gain"],
)


def freeze(root):
    save(root / "rule.json", dict(rule=RULE, shortlist=digest(root / "frozen.json"), pairs=FRESH))


def decide(root):
    packet = json.loads((root / "rule.json").read_bytes())
    if packet["rule"] != RULE or packet["shortlist"] != digest(root / "frozen.json"):
        raise ValueError("changed plan")
    plans = json.loads((root / "frozen.json").read_bytes())["plans"]
    inputs = {}

    def read(pair, stem):
        path = root / "audit" / str(pair[0]) / f"{stem}.json"
        inputs[str(path.relative_to(root))] = digest(path)
        return json.loads(path.read_bytes())

    banks = [read(pair, "audit") for pair in FRESH]
    reports = [read(pair, seed) for pair in FRESH for seed in pair]
    results = {}
    for name in plans:
        counts = [d[name]["counts"] for d in banks]
        if any(
            c["scored"] != 2400 or c["clf"] != 1600 or c["delivered"] != plans[name][TASKS[0]][-1]
            for c in counts
        ):
            raise ValueError("incomplete population")
        primary = np.array(
            [[p[name]["after"][task]["coverage"] for task in TASKS] for p in reports]
        )

        def sensitivity(model, key, reports=reports):
            return np.array(
                [[p[model]["sensitivity"][task][key] for task in TASKS] for p in reports]
            )

        lower = sensitivity(name, "q10")
        gain = (sensitivity(name, "behavior") - sensitivity("incumbent", "behavior")).mean(axis=0)
        passed = (primary >= RULE["primary"]).all(axis=1)
        stable = (lower >= RULE["lower"]).all(axis=1)
        raw = all(
            c["clf_pass"] / c["clf"] >= RULE["et"]
            and c["weak"] / c["clf"] <= RULE["weak"]
            and c["delivered"] >= RULE["delivered"]
            for c in counts
        )
        results[name] = dict(
            raw=raw,
            primary=int(passed.sum()),
            stable=int(stable.sum()),
            worst=primary.min(axis=0).tolist(),
            lower=lower.min(axis=0).tolist(),
            gain=gain.tolist(),
            delivery=counts[0]["delivered"],
            margin=float(min((primary - RULE["primary"]).min(), (lower - RULE["lower"]).min())),
            eligible=bool(
                raw
                and passed.all()
                and stable.all()
                and gain[0] >= RULE["classification_gain"]
                and gain[1] >= RULE["regression_gain"]
            ),
        )
    eligible = [k for k, v in results.items() if v["eligible"]]
    leader = max(
        eligible,
        key=lambda k: (results[k]["delivery"], results[k]["margin"], results[k]["gain"][0]),
        default="incumbent",
    )
    save(
        root / "decision.json",
        dict(
            leader=leader,
            status="PRODUCTION_HOLD",
            results=results,
            inputs=inputs,
            rule=digest(root / "rule.json"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--freeze", action="store_true")
    args = p.parse_args()
    (freeze if args.freeze else decide)(args.root)
