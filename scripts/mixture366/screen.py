"""Score paired synthetic discovery panels or a preselected fresh address schedule."""

import argparse
import json
import multiprocessing as mp
import resource
import time
import warnings
from pathlib import Path

import numpy as np
from measure import descriptors, scores
from response import FAMILIES, SETTINGS, draw


def score(job):
    root, i, family, setting, *shape = job
    start = time.monotonic()
    info, t = draw(root, i, family, setting, *shape)
    return observation(info, t, i, family, setting, start)


def observation(info, t, i, family, setting, start):
    if t.accepted:
        t.episode()
    info.update(
        family=family,
        setting=setting,
        address=i,
        task="classification" if i % 3 else "regression",
        delivered=t.accepted,
        accepted=t.accepted,
        reason=t.reason,
        pvalue=t.pvalue,
        ceiling=None,
        raw_ceiling=None,
        identity=t.identity,
        postprocess_s=time.monotonic() - start,
        features=descriptors(t.x, t.context),
        classes=len(np.unique(t.y)) if i % 3 else 0,
        scores=scores(t.x, t.y, t.context, t.classification),
        audit_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    return info


def schedule(name, offset=0):
    if name == "discovery":
        rng = np.random.default_rng(36603)
        for block in range(0, 2400, 84):
            for slot in range(12):
                for j, family in enumerate(rng.permutation(FAMILIES)):
                    i = block + slot + j * 12
                    if i < 2400:
                        for k in range(len(SETTINGS)):
                            yield i, str(family), k
    elif name in ("anchor", "baseline", "paired"):
        start = offset + {"anchor": 3600, "baseline": 4800, "paired": 6000}[name]
        for i in range(start, start + 1200):
            yield i, "native", 0
    else:
        plan = json.loads(Path(name).read_bytes())
        weights = plan["weights"]
        profile = plan["profile"]
        if profile not in ("compact", "diverse") or tuple(map(tuple, plan["settings"])) != SETTINGS:
            raise ValueError("unrecognized search profile")
        first = plan.get("offset", 0)
        if offset < first:
            raise ValueError("incorrect validation partition")
        expected = FAMILIES if profile == "diverse" or first else FAMILIES[1:]
        if (
            tuple(f for f, k, w in weights) != expected
            or any(
                type(w) is not int or w < 1 or type(k) is not int or k not in range(len(SETTINGS))
                for f, k, w in weights
            )
            or (profile == "compact" and first and not 15 <= weights[0][2] <= 25)
            or (profile == "diverse" and not 50 <= weights[0][2] <= 60)
        ):
            raise ValueError("invalid response weights")
        for slot in range(12):
            names = [(family, k) for family, k, w in plan["weights"] for _ in range(w)]
            if len(names) != 100:
                raise ValueError("bad weight sum")
            for j, pos in enumerate(np.random.default_rng([36604, slot]).permutation(100)):
                yield offset + 6000 + slot + 12 * j, *names[pos]


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("plan")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--offset", type=int, choices=(0, 3600, 7200, 10800, 14400), default=0)
    args = parser.parse_args()
    with args.out.open("x") as f, mp.get_context("fork").Pool(args.workers) as pool:
        for i, r in enumerate(
            pool.imap(score, ((args.root, *job) for job in schedule(args.plan, args.offset))), 1
        ):
            print(json.dumps(r, allow_nan=False), file=f, flush=True)
            if i % 500 == 0:
                print(i, flush=True)
