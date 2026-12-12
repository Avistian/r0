"""Generate narrow targets from exposed columns, keeping the same proposal addresses."""

import argparse
import json
import multiprocessing as mp
import time
import warnings
from pathlib import Path

import numpy as np
from confirm import digest
from difficulty_draw import DISCOVERY, FRESH, pair
from difficulty_search import compose, load
from portfolio import ledger
from response import N, native
from robust_report import metrics, save
from screen import observation

from r0.modules.generation import TrainingMixture


def visible(job):
    bank, r = job
    i, f, k = r["address"], r["family"], r["setting"]
    start = time.monotonic()
    info, x, y = native(bank, i)
    if info["sha256"] != r["sha256"]:
        raise ValueError("unmatched raw task")
    original, _ = pair(x, y, i, f, k, 2)
    order = np.random.default_rng([36752, i]).permutation(x.shape[1])
    counts = [len(np.unique(x[:N, j])) for j in order]
    # Prefer context-varying columns, breaking ties by independent random order.
    cols = order[np.argsort(-np.array(counts), kind="stable")[:4]]
    plan = TrainingMixture("reference", core="official")
    result = []
    for exposed in (original, x[:, cols]):
        features, target = pair(exposed, y, i, f, k, 0)
        t = plan.observe(i, features, target)
        result.append(observation(info.copy(), t, i, f, k, start))
        start = time.monotonic()
    return result


def run(root, prior):
    folder = root / "visible"
    folder.mkdir()
    with mp.get_context("fork").Pool(6) as pool:
        for seed in (*DISCOVERY, *FRESH):
            bank = root if seed in FRESH else prior / "next" if seed == 36740 else prior
            anchor, baseline, pools = load(root, prior, seed)
            old = compose(pools, "0000000")
            raw = root / "crossed" / f"{seed}.jsonl"
            if digest(raw) != json.loads(raw.with_suffix(".json").read_bytes())["sha256"]:
                raise ValueError("changed source")
            records = ledger(raw)
            ids = [j for j, (_, _, mode) in enumerate(records) if mode == "narrow"]
            changed = pool.map(visible, [(bank, old[j]) for j in ids], chunksize=3)
            panel = dict(native=baseline, incumbent=old)
            weak = {}
            for arm, label in enumerate(("same", "four")):
                subset = dict(zip(ids, [r[arm] for r in changed], strict=True))
                if any(
                    old[j]["address"] != r["address"]
                    or (arm == 0 and records[j][0]["features"] != r["features"])
                    for j, r in subset.items()
                ):
                    raise ValueError("misaligned intervention")
                panel[label] = [subset.get(j, r) for j, r in enumerate(old)]
                panel[label + "_combined"] = [subset.get(j, r[0]) for j, r in enumerate(records)]
                weak[label] = sum(
                    r["scores"]["gbdt"] < 0.02 and r["task"] == "classification"
                    for r in subset.values()
                )
            path = folder / f"{seed}.jsonl"
            with path.open("x") as f:
                for r in changed:
                    print(json.dumps(r, allow_nan=False), file=f)
            save(
                folder / f"{seed}.json",
                dict(
                    sha256=digest(path),
                    replaced=len(ids),
                    weak=weak,
                    metrics=metrics(panel, anchor),
                ),
            )
            print(seed, flush=True)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("prior", type=Path)
    args = parser.parse_args()
    run(args.root, args.prior)
