"""Reproduce the two shortlists using synthetic measurements only."""

import argparse
import json
from pathlib import Path

import numpy as np
from allocation import PAIRS
from joint_grid import EVERY, quotas, settings

RESPONSES = ((0, 100), (2, 75), (1, 50), (5, 100), (4, 50), (2, 0), (5, 25))


def classification(root):
    p = root / "clf1"
    files = [p / f"{seed}.npz" for pair in EVERY for seed in pair]
    keys = np.loadtxt(p / "settings.csv", delimiter=",")
    if not np.array_equal(keys, settings()):
        raise ValueError("classification settings mismatch")
    t = [np.load(f) for f in files]
    a = np.stack([z["values"] for z in t])
    b = np.stack([np.median(z["probes"], axis=1) for z in t])
    m = np.minimum(a[:, :, 0], np.quantile(a, 0.1, axis=2))
    if m.shape != (18, 8193) or not np.isfinite(m + b).all():
        raise ValueError("incomplete classification screen")
    floor = m.min(0)
    ok = floor >= 0.85
    top = {0}
    for score in [floor, m.mean(0), b.mean(0), b.min(0), floor + 0.25 * b.mean(0)]:
        order = np.argsort(-score, kind="stable")
        top.update(map(int, order[ok[order]][:4]))
    top.update(map(int, np.argsort(-floor, kind="stable")[:6]))
    return {str(j): keys[j].tolist() for j in sorted(top)}


def regression(root):
    g = root / "grid1"
    files = [g / f"{seed}.csv" for pair in PAIRS for seed in pair]
    t = np.stack([np.loadtxt(p, skiprows=1, delimiter=",") for p in files])
    if (
        t.shape != (6, 76875, 10)
        or not np.array_equal(t[:, :, :4], np.broadcast_to(t[0, :, :4], t[:, :, :4].shape))
        or not np.isfinite(t).all()
    ):
        raise ValueError("incomplete regression screen")
    quota = np.loadtxt(g / "quotas.csv", skiprows=1, delimiter=",", dtype=int)
    if not np.array_equal(quota, quotas()):
        raise ValueError("regression quotas mismatch")
    out = {}
    for shape, noise in RESPONSES:
        idx = np.flatnonzero((t[0, :, 0] == shape) & (t[0, :, 1] == noise) & (t[0, :, 3] >= 0))
        a = t[:, idx, :]
        m = a[:, :, 4:6].min(axis=(0, 2))
        b = a[:, :, 6].mean(0)
        p = a[:, :, 7].mean(0)
        u = a[:, :, 9].mean(0)
        ok = (m >= 0.8) & (a[:, :, 8].min(0) > 0)
        for label, metric in [
            ("balanced", m + 0.5 * b + 0.0007 * u - 0.000055 * p),
            ("support", b),
            ("coverage", m),
            ("diverse", -p),
            ("useful", u),
        ]:
            if not ok.any():
                continue
            i = np.argmax(np.where(ok, metric, -np.inf))
            key = f"{shape}_{noise}_{label}"
            out[key] = dict(
                plan="breadth" if (shape, noise) == (5, 25) else f"r{shape}_{noise}",
                k=int(a[0, i, 2]),
                quota=quota[int(a[0, i, 3])].tolist(),
                dev=[m[i], b[i], p[i], u[i]],
            )
    out["pilot"] = dict(plan="r0_100", k=12, quota=quota[0].tolist())
    return out


def verify(root):
    for key, fn in [("clf", classification), ("reg", regression)]:
        path = root / f"{key}.json"
        expected = json.dumps(fn(root), indent=1)
        if not path.exists():
            with path.open("x") as stream:
                stream.write(expected)
        if path.read_text() != expected:
            raise ValueError(f"changed {key} shortlist")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    verify(p.parse_args().root)
