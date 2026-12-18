"""Evaluate prospective draws on independent historical synthetic discovery panels."""

import json
from collections import Counter

import numpy as np
import walkthrough_reference as reference
from behavior import PROBES
from report import KEYS, TASKS
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

BANK = "22eb9c8a38c324787cbd5ef1d232ba74b95afe3aceeb6f5d36db2420fc7cf4c1"
FLOORS = np.asarray([1, 0.01, 0.01, 0.01, 0.01, 0.001, 0.01, 0.001] + [0.01] * 4)
SECTIONS = {"shape": slice(0, 8), "behavior": slice(8, 12), "joint": slice(0, 12)}


def discovery(root, exclude=()):
    """Blocks 32–47 precede the historical comparison in 48–63."""
    seen = set(exclude)
    panels = []
    hashes = []
    for block in range(32, 48):
        folder = root / f"bank{block}"
        plan = reference.sha((folder / "frozen.json").read_bytes())
        sources = sorted(p for p in folder.iterdir() if p.name.isdigit())
        if len(sources) != 2:
            raise ValueError("unexpected number of discovery references")
        for p in sources:
            ledger = json.loads((p / "receipt.json").read_bytes())
            anchor = baseline = None
            for file in ("anchor.jsonl", "baseline.jsonl"):
                raw = (p / file).read_bytes()
                value = reference.sha(raw)
                if ledger["frozen"] != plan or ledger["files"][file] != value:
                    raise ValueError("unexpected discovery inputs")
                hashes.append(value)
                rows = list(map(json.loads, raw.splitlines()))
                if len(rows) != 1200:
                    raise ValueError("incomplete discovery reference")
                reference.disjoint(rows, seen)
                seen.update(r["sha256"] for r in rows)
                if file == "anchor.jsonl":
                    anchor = rows
                else:
                    baseline = rows
            panels.append((p.name, anchor, baseline))
    if reference.sha("".join(hashes).encode()) != BANK or len(seen) - len(exclude) != 76800:
        raise ValueError("changed historical discovery reference")
    return panels, seen


def probabilities(population, size):
    """Pr(at least one hit) by available hit count for a uniform draw without replacement."""
    if not 0 < size <= population:
        raise ValueError("unexpected sample size")
    remaining = np.arange(population, 0, -1, dtype=np.float64)
    no_hit = np.cumprod(np.maximum(0, remaining - size) / remaining)
    return np.concatenate(([0.0], 1 - no_hit))


def matrix(rows):
    x = np.asarray([[r["features"][k] for k in KEYS] for r in rows])
    z = np.asarray([[r["scores"][k] for k in PROBES] for r in rows])
    if not np.isfinite(x).all() or not np.isfinite(z).all():
        raise ValueError("nonfinite reference descriptors")
    return np.column_stack((x, np.clip(z, -1, 1)))


def hit_counts(candidates, membership, target, radii):
    """Use the reference's inclusive distance test even at a rounded square root."""
    tree = cKDTree(candidates)
    remaining = np.arange(len(target))
    result = np.zeros((len(target), membership.shape[1]), dtype=np.int32)
    size = 32
    while len(remaining):
        size = min(size, len(candidates))
        distances, indices = tree.query(target[remaining], k=np.arange(1, size + 1))
        inside = distances <= radii[remaining, None]
        # A full row could have additional tied neighbors. Only count complete rows.
        done = ~inside[:, -1] | (size == len(candidates))
        valid = inside[done]
        hits = indices[done][valid]
        offsets = np.concatenate(([0], np.cumsum(valid.sum(axis=1))))
        values = np.ones(len(hits), dtype=np.int32)
        adjacent = csr_matrix((values, hits, offsets), shape=(int(done.sum()), len(candidates)))
        result[remaining[done]] = adjacent @ membership
        remaining = remaining[~done]
        size *= 2
    return result


def arrangement(draws, task):
    seen = {}
    observed = []
    slots = []
    for options in draws.values():
        members = []
        for option in options:
            if option.obs["task"] == task:
                i = seen.setdefault(option.identity, len(seen))
                if i == len(observed):
                    observed.append(option.obs)
                elif observed[i] != option.obs:
                    raise ValueError("changed observation in second recipe")
                members.append(i)
        if len(members) != len(set(members)):
            raise ValueError("repeated observation")
        slots.append(members)
    if len({len(v) for v in slots}) != 1:
        raise ValueError("different task weights across recipes")
    membership = np.zeros((len(observed), len(slots)), dtype=np.int32)
    for j, ids in enumerate(slots):
        membership[ids, j] = 1
    return matrix(observed), membership, len(slots[0])


def expected(draws, panels):
    """Compute neighbor hits once across all candidates, then form per-draw expectations."""
    report = {name: {} for name in draws}
    for task in TASKS:
        values, membership, population = arrangement(draws, task)
        scores = {label: [] for label in SECTIONS}
        for seed, anchor, baseline in panels:
            accepted = [r for r in anchor if r["accepted"] and r["task"] == task]
            size = min(len(accepted), sum(r["accepted"] and r["task"] == task for r in baseline))
            prob = probabilities(population, size)
            ids = np.random.default_rng(366).permutation(len(accepted))[:size]
            a = matrix([accepted[i] for i in ids])
            scale = np.maximum(a.std(0), FLOORS)
            for label, section in SECTIONS.items():
                points = (a / scale)[:, section]
                radius = cKDTree(points).query(points, k=4)[0][:, 3]
                counts = hit_counts(values[:, section] / scale[section], membership, points, radius)
                scores[label].append(np.mean(prob[counts], axis=0))
            print(f"discovery={seed} task={task}", flush=True)
        for j, name in enumerate(draws):
            result = {}
            for label, readings in scores.items():
                x = np.array(readings)[:, j]
                result[label] = float(x.mean())
                if label == "shape":
                    result["shape_q10"] = float(np.quantile(x, 0.10))
            report[name][task] = result
    return report


def profile(options):
    groups = {k: [] for k in ("binary", "multiclass", "regression")}
    for item in options:
        groups[item.obs["effective"]].append(item)
    if {k: len(v) for k, v in groups.items()} != dict(
        binary=3334, multiclass=3333, regression=3333
    ):
        raise ValueError("unexpected corrected task distribution")
    counts = dict(
        typed=sum(i.typed for i in options),
        missing=sum(i.obs["support_missing"] > 0 for i in options),
        narrow=sum(i.width <= 4 for i in options),
        wide=sum(i.width > 64 for i in options),
        imbalanced=sum(i.imbalanced for i in groups["binary"]),
        simple=sum(i.quality["simple"] for i in groups["binary"]),
        two_levels=sum(i.low_levels for i in groups["regression"]),
        masked=sum(i.corruption is not None for i in options),
    )
    per_task = {}
    for kind, members in groups.items():
        per_task[kind] = dict(
            useful=sum(i.quality["both_useful"] for i in members),
            hard=sum(i.quality["both_hard"] for i in members),
            typed=sum(i.typed for i in members),
            masked=sum(i.obs["support_missing"] > 0 for i in members),
            wide=sum(i.width > 64 for i in members),
        )
    return dict(
        pools=Counter(item.arm for item in options),
        columns=sum(i.width for i in options),
        counts=counts,
        tasks=per_task,
    )


def compare(profile, coverage, replacements):
    """Fixed synthetic ranking with minimum support, quality and diversity requirements."""
    counts = profile["counts"]
    tasks = profile["tasks"]
    minima = dict(typed=5000, missing=800, narrow=150, wide=200, imbalanced=1334)
    violations = [k for k, limit in minima.items() if counts[k] < limit]
    if counts["simple"] > 166:
        violations.append("simple")
    if counts["two_levels"] > 33:
        violations.append("two_levels")
    if min(v["useful"] for v in tasks.values()) < 1667:
        violations.append("useful")
    if min(replacements.values()) < 1000:
        violations.append("near_duplicate")
    targets = dict(typed=6500, missing=1800, narrow=450, wide=800, imbalanced=1667)
    levels = [min(1.0, counts[k] / value) for k, value in targets.items()]
    levels.append(min(1.0, min(v["hard"] for v in tasks.values()) / 250))
    breadth = sum(levels) / len(levels)
    weights = dict(shape=0.35, behavior=0.20, joint=0.20, shape_q10=0.10)
    score = 0.15 * breadth + sum(w * min(coverage[t][k] for t in TASKS) for k, w in weights.items())
    return dict(
        score=score,
        violations=violations,
        breadth=breadth,
        replacements=replacements,
        coverage=coverage,
        **profile,
    )


def choose(results):
    eligible = [name for name, row in results.items() if not row["violations"]]
    if not eligible:
        raise ValueError("no eligible challenger")
    return min(eligible, key=lambda k: (-results[k]["score"], k))
