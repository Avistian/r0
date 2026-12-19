"""Reproduce the two class decisions and the paired summary from anonymous rates."""

import json

import numpy as np
from view_comparisons import DOC, read

THRESHOLD_SHA = "270d7b6a1f358b5d55650a4a2f255b056547cc126a0c72b4a63b2f20b79153b0"
ROOT = DOC / "context-catalog"
LABELS = ("a", "b", "released")
STATS = ("default_recall", "default_fpr", "target_recall", "target_fpr")


def analyze(path=ROOT / "context-cutoffs.csv", digest=THRESHOLD_SHA):
    rows = read(path, digest)
    cases = {}
    for row in rows:
        number = int(row["number"])
        label = row["model"]
        if (
            not 1 <= number <= 48
            or label not in LABELS
            or label in cases.setdefault(number, {})
            or any(not 0 <= float(row[k]) <= 1 for k in ("cutoff", *STATS))
            or not 99 <= int(row["majority"]) < int(row["calibration"]) < int(row["labeled"])
            or int(row["queries"]) < 1
        ):
            raise ValueError("invalid or duplicate cutoff entry")
        cases[number][label] = row
    if len(cases) != 16:
        raise ValueError("expected 16 imbalanced datasets")
    sizes = ("labeled", "calibration", "majority", "queries")
    for item in cases.values():
        if (
            set(item) != set(LABELS)
            or len({tuple(r[k] for k in sizes) for r in item.values()}) != 1
        ):
            raise ValueError("different panel sizes")
    if sum(int(item["a"]["queries"]) for item in cases.values()) != 15922:
        raise ValueError("unmatched question counts")
    for number, item in cases.items():
        n = int(item["a"]["labeled"]) + int(item["a"]["calibration"])
        if not 0 <= n - 4 * int(item["a"]["calibration"]) <= 6:
            raise ValueError(f"unmatched calibration size {number}")
    out = {k: {} for k in ("original", "released", "difference")}
    draws = np.random.default_rng(36709).integers(0, 16, (10000, 16))
    for k in STATS:
        m = np.asarray([[float(rec[label][k]) for label in LABELS] for rec in cases.values()])
        gap = m[:, 2] - m[:, :2].mean(1)
        out["difference"][k] = dict(
            mean=float(gap.mean()),
            interval=np.quantile(gap[draws].mean(1), [0.025, 0.975]).tolist(),
        )
        out["original"][k] = float(m[:, :2].mean())
        out["released"][k] = float(m[:, 2].mean())
    return out


if __name__ == "__main__":
    print(json.dumps(analyze(), sort_keys=True, allow_nan=False, indent=2))
