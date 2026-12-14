"""Context-only pilot ranking with FP32 descriptors, distances and marginal gains."""

import numpy as np
from allocation import FLOORS
from concentrated import priority
from core_share import role
from exposure import quota
from historical import SETTINGS, greedy
from report import KEYS, TASKS
from scipy.linalg import eigvalsh
from wide_score import wide_order

from r0.modules.generation import mixture_numeric

F = np.float32


def features(table):
    x = table.x[: table.context]
    z = mixture_numeric(x, len(x))
    width = z.shape[1]
    gram = z.T @ z / len(x)
    ev = np.maximum(eigvalsh(gram), 0)
    share = ev / np.maximum(ev.sum(), F(1e-12))
    unique = np.array([len(np.unique(c[np.isfinite(c)])) for c in x.T], dtype=F)
    values = (
        width,
        np.exp(-np.sum(share * np.log(share + 1e-15))) / width,
        np.mean(unique <= 10, dtype=F),
        np.median(unique / len(x)),
        np.isnan(x).mean(dtype=F),
        np.mean(np.abs(z) > 3, dtype=F),
        np.median(abs(np.mean(z**3, axis=0))),
        np.mean(np.abs(np.triu(gram, 1))),
    )
    return dict(zip(KEYS, map(float, values), strict=True))


def distances(rows, panel):
    result = np.zeros((len(rows), len(panel)), dtype=F)
    for k in range(len(KEYS)):
        result += np.square(rows[:, None, k] - panel[:, k])
    return np.sqrt(result, out=result)


def affinities(rows, panels, width):
    values = np.asarray([[r["features"][k] for k in KEYS] for r in rows], dtype=F)
    kernel = np.empty((len(rows), sum(map(len, panels))), dtype=F)
    offset = 0
    for panel in panels:
        x = np.asarray(panel, dtype=F)
        if len(x) < 4:
            raise ValueError("insufficient reference")
        scale = np.maximum(x.std(0), np.asarray(FLOORS, dtype=F))
        x = x / scale
        radii = np.partition(distances(x, x), 3, axis=1)[:, 3]
        d = distances(values / scale, x) / np.maximum(radii, 1e-8)
        kernel[:, offset : offset + len(x)] = np.clip((1.2 - d / width) * 2.5, 0, 1)
        offset += len(x)
    return kernel


def select(arm, data, panels, policy):
    base, wide, shape = data
    history = arm == "history"
    key = policy[:-2]
    targets = ((280, 96, 296), (224, 0, 112)) if history else quota(key[4])
    selected = set()
    for t, task in enumerate(TASKS):
        groups = [
            (wide_order if history else priority)(wide, task),
            *[
                [r for r in shape if r["accepted"] and r["task"] == task and r["operation"] == op]
                for op in ("narrow", "masked", "tail")
            ],
        ]
        counts = tuple(n * (2 - t) // 3 for n in key[:4])
        extra = [r for group, n in zip(groups, counts, strict=True) for r in group[:n]]
        if len(extra) != sum(counts):
            raise ValueError("shortage of eligible proposals for frozen quotas")
        rows = sorted(
            (r for r in base if r["accepted"] and r["task"] == task), key=lambda r: r["address"]
        )
        roles = np.asarray([role(r) for r in rows])
        need = np.asarray(targets[t]) - np.bincount([role(r) for r in extra], minlength=3)
        if np.any(need < 0) or np.any(need > np.bincount(roles, minlength=3)):
            raise ValueError("shortage of eligible proposals for frozen quotas")
        width, decay = SETTINGS[policy[-2 + t]]
        kernel = affinities(rows, panels[task], width)
        selected.update(r["address"] for r in extra)
        selected.update(rows[i]["address"] for i in greedy(kernel, roles, need, decay, fp32=True))
    return selected
