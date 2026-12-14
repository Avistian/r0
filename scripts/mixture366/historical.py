"""Estimate marginal support from old synthetic reference panels only."""

import json
from itertools import product

import numpy as np
from allocation import FLOORS, matrix
from confirm import digest
from core_share import role
from joint_validation import disjoint
from numeric_validation import OFFSETS, packet
from portfolio import ledger
from report import TASKS
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from wide_score import ranked, wide_order

SETTINGS = list(product((0.9, 1.0, 1.12), (0.5, 0.85)))
SHAPES = (
    (48, 15, 12, 24),
    (60, 9, 12, 12),
    (48, 9, 24, 36),
    (60, 15, 24, 36),
    (48, 9, 12, 12),
    (60, 9, 12, 36),
)


def history(w, raw):
    packet(w)
    seen = set()
    files = {}
    panels = {t: [] for t in TASKS}
    for seed, offset in OFFSETS.items():
        folder = w / str(seed)
        receipt = json.loads((folder / "receipt.json").read_bytes())
        if digest(w / "frozen.json") != receipt["frozen"]:
            raise ValueError("changed historical plan")
        for tag, start in (("anchor", 3600), ("baseline", 4800)):
            path = folder / f"{tag}.jsonl"
            sha = digest(path)
            if sha != receipt["files"][path.name]:
                raise ValueError("changed historical ledger")
            files[str(path.relative_to(w))] = sha
            rows = ledger(path)
            if [r["address"] for r in rows] != list(range(offset + start, offset + start + 1200)):
                raise ValueError("changed historical addresses")
            disjoint(seen, [r["sha256"] for r in rows], 1200)
            for task in TASKS:
                panels[task].append(
                    matrix([r for r in rows if r["accepted"] and r["task"] == task], False)
                )
    if seen.intersection(raw):
        raise ValueError("historical source overlap")
    return panels, files


def distances(y, panels):
    pieces = []
    for x in panels:
        if len(x) < 4:
            raise ValueError("insufficient reference")
        z = np.maximum(x.std(0), FLOORS)
        radius = cKDTree(x / z).query(x / z, k=4)[0][:, 3]
        pieces.append(cdist(y / z, x / z) / np.maximum(radius, 1e-8))
    return np.hstack(pieces)


def greedy(kernel, roles, limits, decay, *, weights=None, fp32=False):
    remaining = np.array(limits, copy=True)
    if np.any(remaining < 0) or np.any(remaining > np.bincount(roles, minlength=3)):
        raise ValueError("infeasible quota")
    k = csr_matrix(kernel)
    kt = k.T.tocsr()
    dtype = np.float32 if fp32 else np.float64
    residual = np.ones(k.shape[1], dtype=dtype)
    if weights is not None:
        residual = np.asarray(weights, dtype=dtype).copy()
        if (
            residual.shape != (k.shape[1],)
            or not np.isfinite(residual).all()
            or np.any(residual <= 0)
        ):
            raise ValueError("invalid historical weights")
        score = k @ residual
    else:
        score = np.asarray(k.sum(axis=1)).ravel()
    take = np.zeros(k.shape[0], bool)
    score[remaining[roles] == 0] = -np.inf
    for _ in range(sum(remaining)):
        i = score.argmax()
        take[i] = True
        remaining[roles[i]] -= 1
        if remaining[roles[i]] == 0:
            score[roles == roles[i]] = -np.inf
        score[i] = -np.inf
        a, b = k.indptr[i : i + 2]
        ix = k.indices[a:b]
        changes = residual[ix] * k.data[a:b] * decay
        residual[ix] -= changes
        for col, v in zip(ix, changes, strict=True):
            c, d = kt.indptr[col : col + 2]
            score[kt.indices[c:d]] -= kt.data[c:d] * v
    return np.flatnonzero(take)


def options(data, prior, task, shapes=SHAPES, labels=None):
    base, wide, shape = data
    rows = sorted(
        [r for r in base if r["accepted"] and r["task"] == task], key=lambda r: r["address"]
    )
    roles = np.array([role(r) for r in rows])
    radius = distances(matrix(rows, False), prior[task])
    t = TASKS.index(task)
    targets = np.array([(280, 96, 296), (224, 0, 112)][t])
    groups = [
        wide_order(wide, task),
        *[
            [r for r in shape if r["accepted"] and r["task"] == task and r["operation"] == op]
            for op in ("narrow", "masked", "tail")
        ],
    ]
    fixed = {}
    for key in shapes:
        extra = [r for group, n in zip(groups, key, strict=True) for r in group[: n * (2 - t) // 3]]
        if len(extra) == sum(key) * (2 - t) // 3:
            fixed[key] = extra
    choices = {}
    for label in range(-1, len(SETTINGS)) if labels is None else labels:
        if label == -1:
            rank = ranked(base, task)
        else:
            width, decay = SETTINGS[label]
            kernel = np.clip((1.2 - radius / width) * 2.5, 0, 1)
        for key, extra in fixed.items():
            n = targets - np.bincount([role(r) for r in extra], minlength=3)
            if label == -1:
                rest = [r for i, v in enumerate(n) for r in [r for r in rank if role(r) == i][:v]]
            else:
                rest = [rows[i] for i in greedy(kernel, roles, n, decay)]
            chosen = sorted(extra + rest, key=lambda r: r["address"])
            if len(chosen) != sum(targets):
                raise ValueError("short history selection")
            choices[(*key, label)] = chosen
    return choices
