"""Audit bootstrap precision for a frozen decision. These diagnostics cannot reselect the winner."""

import argparse
import hashlib
import json
from pathlib import Path

import course_replay as replay
import numpy as np

TAIL = 0.025 / 15
BLOCK_SIZE = 10_000
SEED = 36796


def sample(tasks, scores, rng, count):
    """Resample whole datasets together across recipes, within task."""
    total = np.zeros((count, scores.shape[1]))
    for task in replay.TASKS:
        matched = scores[tasks == task]
        ids = rng.integers(len(matched), size=(count, len(matched)))
        total += matched[ids].mean(axis=1)
    return total / len(replay.TASKS)


def lower_bracket(tasks, margins, probability=TAIL, size=1 << 19):
    """Approximate a population bootstrap quantile by convolving the three discrete laws.

    One bootstrap replicate sums n independent draws from each n-dataset stratum.
    After scaling by 1/(3n), floor each centered draw to a lattice. Summing can
    then lose at most one lattice step per draw. Use zero padding to prevent
    circular wraparound. Include a small numerical tolerance on both axes.
    """
    parts = []
    for task in replay.TASKS:
        group = margins[tasks == task]
        parts.append(group / (len(group) * len(replay.TASKS)))
    offset = sum(len(x) * x.min() for x in parts)
    width = sum(len(x) * np.ptp(x) for x in parts)
    if not width:
        return [float(offset)] * 2
    step = width / (size - 2)
    product = np.ones(size // 2 + 1, dtype=complex)
    last = 0
    for part in parts:
        counts = np.bincount(np.floor((part - part.min()) / step).astype(int))
        last += (len(counts) - 1) * len(part)
        product *= np.fft.rfft(counts / len(part), n=size) ** len(part)
    if last >= size:
        raise ArithmeticError("insufficient zero padding")
    mass = np.fft.irfft(product, n=size)
    tol = 1e-10
    if np.abs(mass[last + 1 :]).sum() + abs(mass[mass < 0].sum()) + abs(mass.sum() - 1) > tol:
        raise ArithmeticError("convolution lost probability mass")
    cdf = np.cumsum(np.maximum(mass[: last + 1], 0))
    cdf /= cdf[-1]
    lo, hi = np.searchsorted(cdf, [probability - tol, probability + tol])
    return [float(offset + lo * step - 1e-12), float(offset + (hi + len(margins)) * step + 1e-12)]


def audit(raw, blocks=100):
    try:
        names, tasks, _, values = replay.errors(raw)
    except ValueError as exc:
        raise ValueError("expected six complete pairs") from exc
    if tuple(names) != replay.NAMES:
        raise ValueError("expected six complete pairs")
    if blocks < 1:
        raise ValueError("at least one block is required")
    frozen = replay.analyze(raw)
    rng = np.random.default_rng(SEED)
    scores = values.mean(axis=2)
    draws = np.stack([sample(tasks, scores, rng, BLOCK_SIZE) for _ in range(blocks)])
    rows = []
    for pair in frozen["comparisons"]:
        high, low = pair["higher"], pair["lower"]
        i, j = names.index(high), names.index(low)
        diff = draws[:, :, i] - draws[:, :, j]
        lo, hi, left, right = np.quantile(diff, [0.025, 0.975, TAIL, 1 - TAIL])
        rows.append(
            dict(
                higher=high,
                lower=low,
                mean=pair["mean"],
                both_seeds=min(pair["seeds"]) > 0,
                registered=pair["simultaneous"],
                interval=[float(lo), float(hi)],
                simultaneous=[float(left), float(right)],
                below_or_equal=int((diff <= 0).sum()),
                blocks_above_zero=int((np.quantile(diff, TAIL, axis=1) > 0).sum()),
                lower_bracket=lower_bracket(tasks, scores[:, i] - scores[:, j]),
            )
        )
    choice = frozen["choice"]
    return dict(
        errors_sha256=frozen["errors_sha256"],
        draws=BLOCK_SIZE * blocks,
        blocks=blocks,
        seed=SEED,
        tail=TAIL,
        choice=choice,
        diagnostic_only=True,
        registered_clear=frozen["clear"],
        diagnostic_clear=choice == frozen["ranking"][0]
        and all(
            row["both_seeds"] and row["simultaneous"][0] > 0
            for row in rows
            if row["higher"] == choice
        ),
        contrasts=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("errors", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = args.errors.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.sha256:
        raise ValueError("errors digest mismatch")
    report = audit(raw)
    with args.out.open("x", encoding="ascii") as output:
        json.dump(report, output, allow_nan=False, sort_keys=True, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
