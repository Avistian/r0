"""Fresh panels for an input ablation and a more varied response distribution."""

import argparse
import json
import multiprocessing as mp
import time
import warnings
from pathlib import Path

import numpy as np
from confirm import digest
from measure import mixture_numeric
from portfolio import ledger
from response import N, native, response
from robust_control import PANELS, SOURCE
from screen import observation, schedule, score

from r0.modules.generation import TrainingMixture


def curved(x, y, i, family, *, classes=None, context=N):
    """Keep the upstream inputs and vary the role of nonlinear signal and label skew."""
    clf = bool(i % 3)
    if classes is not None and (not clf or classes not in (2, 3)):
        raise ValueError("invalid supplemental classes")
    if family == "graph-augmented" and not clf:
        return y
    rng = np.random.default_rng([36711, i])
    z = np.tanh(mixture_numeric(x, context) * 0.8)
    spread = z[:context].std(0)
    pool = np.flatnonzero(spread >= np.median(spread))
    idx = rng.choice(pool, 4, replace=len(pool) < 4)
    a, b, c, d = (z[:, idx] * rng.choice([-1, 1], 4)).T
    if family == "graph-augmented":
        effect = rng.uniform(-1, 1, 10)[y.astype(int)]
        nonlinear = effect + 0.6 * b * c
    elif family == "additive":
        nonlinear = np.abs(a) + np.sin(2 * b) + 0.4 * d
    elif family == "quadratic":
        nonlinear = 1.5 * b * c - 0.8 * d**2
    elif family == "periodic":
        nonlinear = np.sin(rng.uniform(2, 6) * a + b)
    elif family == "soft-routing":
        nonlinear = np.tanh(5 * c) * (a - b)
    elif family == "partition":
        nonlinear = np.where(c > 0, np.sign(b), np.sign(d))
    elif family == "factor":
        nonlinear = np.tanh(a + b) * np.tanh(c + d)
    else:
        raise ValueError("unknown mechanism")
    strength = rng.uniform(0.25, 1.35)
    signal = a + 0.55 * b + 0.3 * c + 0.1 * d + strength * nonlinear
    signal += rng.uniform(0.03, 0.22) * rng.normal(size=len(x))
    if not clf:
        return signal
    k = int(rng.integers(2, 11)) if classes is None else classes
    shares = 0.4 / k + 0.6 * rng.dirichlet(np.full(k, 1.5))
    edges = np.quantile(signal[:context], shares.cumsum()[:-1])
    return rng.permutation(k)[np.searchsorted(edges, signal)]


def variants(job):
    root, i, f, k = job
    base = score(job)
    start = time.monotonic()
    info, x, y = native(root, i)
    plan = TrainingMixture("reference", core="official")
    # Keep factor inputs paired with their own response. The alternate factor
    # law below uses the upstream input, never a response from unrelated X.
    result = {"incumbent": base}
    if f == "factor":
        result["unmasked"] = base
    else:
        _, target = response(x, y, i, f, k)
        if base["features"]["missing"] == 0:
            result["unmasked"] = base
        else:
            t = plan.observe(i, x, target)
            result["unmasked"] = observation(info.copy(), t, i, f, k, start)
    if f == "graph-augmented" and i % 3 == 0:
        result["curved"] = base
    else:
        start = time.monotonic()
        info, x, y = native(root, i)
        t = plan.observe(i, x, curved(x, y, i, f))
        result["curved"] = observation(info, t, i, f, k, start)
    return result


def generate(root, panels=PANELS):
    with mp.get_context("fork").Pool(8) as pool:
        for seed, offset in panels.items():
            dest = root / str(seed)
            dest.mkdir(exist_ok=True)
            for name in ("anchor", "baseline", "variants"):
                source = SOURCE / "incumbent.json" if name == "variants" else name
                jobs = ((root, *j) for j in schedule(source, offset))
                fn = variants if name == "variants" else score
                with (dest / f"{name}.jsonl").open("x") as stream:
                    for record in pool.imap(fn, jobs, chunksize=4):
                        print(json.dumps(record, allow_nan=False), file=stream)
                print(seed, name, digest(dest / f"{name}.jsonl"), flush=True)


def read(folder, offset):
    variants = ledger(folder / "variants.jsonl")
    result = {name: [] for name in ("incumbent", "unmasked", "curved")}
    for row, (i, f, k) in zip(variants, schedule(SOURCE / "incumbent.json", offset), strict=True):
        if set(row) != set(result):
            raise ValueError("incomplete variant")
        for name, r in row.items():
            if (r["address"], r["family"], r["setting"], r["seed"]) != (i, f, k, 3660000 + i):
                raise ValueError("wrong variant schedule")
            if r["sha256"] != row["incumbent"]["sha256"] or r["accepted"] != r["delivered"]:
                raise ValueError("unpaired variant")
            result[name].append(r)
    return {k: sorted(v, key=lambda r: r["address"]) for k, v in result.items()}


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    generate(parser.parse_args().root)
