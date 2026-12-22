"""Deterministic, disjoint synthetic questions for monitoring. No training stream state."""

import hashlib
import math
import time
from functools import lru_cache
from statistics import fmean

import numpy as np
import torch

from r0.modules import model

from .demand import context_size

EVERY = 1000
VERSION = "r0-stability-256-v2"
SEAL = "f074ea08b420e2751d41689ed5a2ad1df3a62e0932d7820d75b9aed79f66c4c6"
TOLERANCE = 0.02
TASKS = ("binary", "multiclass", "regression")
CLASSES = (2, 4, 0)
# All sizes in every check. Emphasize the cheaper short problems.
COUNTS = {1024: (60, 60, 60), 4096: (18, 17, 17), 10240: (6, 6, 6), 60000: (2, 2, 2)}


def generator(rows, task, draw):
    return np.random.Generator(np.random.PCG64([35091, rows, TASKS.index(task), draw]))


def sample(rows, task, draw, rng):
    """Fixed nonlinear, linear and discrete interactions, unrelated to the training sampler."""
    index = TASKS.index(task)
    if type(draw) is not int or not 0 <= draw < COUNTS[rows][index]:
        raise ValueError("outside fixed probe")
    context = context_size(rows)
    raw = rng.integers(-256, 256, (rows, 9), dtype=np.int32)
    a, b, d, g = raw[:, :4].T
    # A discrete group and two neutral missing-value patterns.
    group = g // 64
    interaction = (a * b) // 128 if draw % 2 else a + b
    signal = interaction + d // 2 + np.where(group % 2 == 0, 75, -75) + raw[:, 8] // 5
    if draw % 3 == 2:
        signal = np.abs(a) + 2 * np.abs(b) + 24 * group + raw[:, 8] // 3
    if draw % 4 >= 2:
        signal = -signal
    raw[:, 3] = 64 * group + 32
    raw[raw[:, 7] < -180, 5] = 0
    raw[raw[:, 6] > 216, 6] = 0
    x = raw[:, rng.permutation(8)].astype("<f4") / 128
    classes = CLASSES[index]
    if classes:
        # Learn cutpoints from support only. No target can alter features or support.
        bins = (
            [context * (9 if draw % 2 else 5) // 10]
            if classes == 2
            else [context * i // 4 for i in range(1, 4)]
        )
        thresholds = np.partition(signal[:context], bins)[bins]
        y = np.searchsorted(thresholds, signal).astype("<i8")
        if len(np.unique(y[:context])) != classes:
            raise ValueError("missing probe class")
    else:
        z = signal[:context].astype(np.float64)
        y = ((signal - z.mean()) / z.std()).astype("<f4")
    return x, y


@lru_cache(maxsize=1)
def _prepare():
    """Cache only CPU inputs. Hash actual values and labels, independently of model identity."""
    panel, h = [], hashlib.sha256(VERSION.encode())
    for n, counts in COUNTS.items():
        for task, count in zip(TASKS, counts, strict=True):
            batch_size = max(1, min(20, 16384 // n))
            for start in range(0, count, batch_size):
                xs, ys = [], []
                for i in range(start, min(start + batch_size, count)):
                    x, y = sample(n, task, i, generator(n, task, i))
                    h.update(f"{n}/{task}/{i}/".encode())
                    h.update(x.tobytes())
                    h.update(y.tobytes())
                    xs.append(x)
                    ys.append(y)
                panel.append(
                    (n, task, torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys)))
                )
    return h.hexdigest(), panel


def prepare():
    digest, panel = _prepare()
    if digest != SEAL:
        raise ValueError("changed synthetic validation panel")
    return panel


def _auc(probabilities, labels):
    """Midrank binary or macro one-vs-rest AUC per table without a quadratic pair matrix."""
    first = 1 if probabilities.size(-1) == 2 else 0
    score = probabilities[..., first:].transpose(1, 2).contiguous()
    positive = labels[..., first:].transpose(1, 2)
    ordered = score.sort(dim=-1).values
    left = torch.searchsorted(ordered, score)
    right = torch.searchsorted(ordered, score, right=True)
    count = positive.sum(dim=-1)
    # Accumulate doubled ranks as integers. Exact ties contribute half a win.
    wins = ((left + right + 1) * positive).sum(dim=-1) - count * (count + 1)
    pairs = count * (score.size(-1) - count)
    return (wins / (2 * pairs)).nanmean(dim=-1)


def _metrics(raw, support, truth, classes):
    """Loss, scale-free improvement over the context constant, and within-problem spread."""
    if classes:
        p = raw[..., :classes].float().softmax(-1)
        prior = torch.nn.functional.one_hot(support, classes).float().mean(1, keepdim=True)
        labels = torch.nn.functional.one_hot(truth, classes)
        loss = (p - labels).square().sum(-1).mean(1)
        base = (prior - labels).square().sum(-1).mean(1)
        spread = (p - p.mean(1, keepdim=True)).abs().sum(-1).mean(1) / 2
        detail = (_auc(p, labels), (p.argmax(-1) == truth).float().mean(1))
    else:
        pred = raw.float().mean(-1)
        loss = (pred - truth).square().mean(1).sqrt()
        base = (support.mean(1, keepdim=True) - truth).square().mean(1).sqrt()
        spread = pred.std(1, correction=0) / truth.std(1, correction=0)
        detail = (1 - (pred - truth).square().mean(1) / truth.var(1, correction=0),)
    return torch.stack([loss, (base - loss) / (base + loss), spread, *detail], dim=1)


@torch.inference_mode()
def measure(heads):
    """Take uncompiled eval copies. No query labels or gradients enter the forward pass."""
    start = time.monotonic()
    keys = set(heads)
    if not keys or any(type(k) is not bool for k in keys):
        raise ValueError("unexpected probe specialists")
    device = next(iter(heads.values())).cls.device
    buckets = {}
    for n, task, features, labels in prepare():
        classes = CLASSES[TASKS.index(task)]
        if bool(classes) not in keys:
            continue
        net = heads[bool(classes)]
        if net.training or net.cls.device != device:
            raise ValueError("need matching evaluation predictors")
        support = context_size(n)
        x = features.to(device)
        y = labels[:, :support].to(device)
        policy = model.TableSchedule(
            64, 2048, recompute=False, packed=True, pooled=True, compact_queries=True
        )
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            raw = net.forward_prepared_tables(x, y, schedule=policy)
        result = _metrics(raw, y, labels[:, support:].to(device), classes)
        buckets.setdefault((n, task), []).append(result)
    rows = []
    for (n, task), pieces in buckets.items():
        m = torch.cat(pieces).cpu().numpy()
        if not np.isfinite(m[:, :3]).all():
            raise ValueError("nonfinite synthetic validation")
        # Descriptive only. Report absent class contrasts as unavailable.
        fields = ("r2",) if task == "regression" else ("auc", "accuracy")
        detail = {}
        for i, key in enumerate(fields, start=3):
            valid = m[np.isfinite(m[:, i]), i]
            detail[key] = float(valid.mean()) if len(valid) else None
            detail[key + "_tables"] = len(valid)
        rows.append(
            dict(
                rows=n,
                task=task,
                count=len(m),
                loss=float(m[:, 0].mean()),
                skill=float(m[:, 1].mean()),
                spread=float(np.median(m[:, 2])),
                **detail,
            )
        )
    return dict(panel=SEAL, seconds=time.monotonic() - start, buckets=rows)


def verify(result, keys=(True, False)):
    expected = [
        (n, t, k)
        for n, counts in COUNTS.items()
        for t, k in zip(TASKS, counts, strict=True)
        if (t != "regression") in keys
    ]
    rows = result["buckets"]
    if (
        result["panel"] != SEAL
        or not 0 < result["seconds"] < math.inf
        or [(r["rows"], r["task"], r["count"]) for r in rows] != expected
        or not all(
            -1 <= r["skill"] <= 1 and 0 <= r["loss"] < math.inf and 0 <= r["spread"] < math.inf
            for r in rows
        )
    ):
        raise ValueError("invalid fixed synthetic validation")
    # Keep a regression at 60k visible even with few tables in that bucket.
    return {
        task: fmean(r["skill"] for r in rows if r["task"] == task)
        for task in TASKS
        if (task != "regression") in keys
    }


def alarms(result, reference):
    scores = verify(result)
    if scores.keys() != reference.keys() or not all(-1 <= v <= 1 for v in reference.values()):
        raise ValueError("invalid synthetic reference")
    return [t for t in scores if scores[t] < reference[t] - TOLERANCE]


def copy_for_probe(net):
    # A training module may have compiled row blocks specialized to gradients.
    copy = model.TabICLv2(net.config, rng=torch.Generator().manual_seed(35091))
    copy.use_fp32_query_scaling()
    copy.load_state_dict(net.state_dict(), strict=True)
    return copy.to(net.cls.device).eval()


def assess(heads):
    """Include model copies and any cold panel generation in the reported wall time."""
    start = time.monotonic()
    result = measure({key: copy_for_probe(net) for key, net in heads.items()})
    result["seconds"] = time.monotonic() - start
    verify(result, tuple(heads))
    return result
