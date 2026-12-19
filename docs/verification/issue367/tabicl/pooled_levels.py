"""Audit the known-level shuffle against the same capped models and resample whole tasks."""

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np
import support_comparison as curves

PAIRS = {name: pair for name, pair in curves.PAIRS.items() if not name.startswith("new-")}
LABELS = tuple(label for pair in PAIRS.values() for label in pair)
ROWS = [i for i, key in enumerate(curves.KEYS) if key[1] == "rare"]
KEYS = [(curves.KEYS[i][0], curves.KEYS[i][2]) for i in ROWS]
STATES = ("pooled", "changed", "unknown")
FIELDS = ["task", "draw", *STATES] + [
    f"{key}_{kind}" for key in ("lookup", *LABELS) for kind in ("intact", "shuffled")
]
SHIFT = [f"{key}_movement" for key in LABELS]


def checked_motion(values):
    v = np.asarray(values, dtype=float)
    if v.shape != (24,) or not np.isfinite(v).all() or (v < 0).any() or (v[:16] > 1.00001).any():
        raise ValueError("invalid prediction movement")
    return v


def errors(values):
    if len(values) != 24 or any(len(row) != 2 for row in values):
        raise ValueError("two errors per task required")
    matrix = np.asarray(values, dtype=float)
    if not np.isfinite(matrix).all() or (matrix < 0).any() or (matrix[:16] > 2.00001).any():
        raise ValueError("invalid error")
    return matrix


def publish(folder, pin, runs, out):
    import category_probe as probe

    prior = curves.read(folder, pin)
    manifest = json.loads(curves.verified(folder / "manifest.json", pin))["runs"]
    if sorted(r[0] for r in runs) != sorted(LABELS):
        raise ValueError("missing, duplicate or unrecognized run")
    states, values, movement = None, {}, {}
    for label, path, digest in runs:
        data = json.loads(curves.verified(Path(path), digest))
        rows = data["rows"]
        if (
            data["diagnostic_only"] is not True
            or data["label"] != label
            or data["weights"] != probe.curve.WEIGHTS[label]
            or data["weights"] != manifest[label]["weights"]
            or data["panel"] != probe.PANEL
            or data["shuffle"] != probe.SHUFFLE
            or [(r["task"], r["draw"]) for r in rows] != KEYS
            or probe.curve.digest([r["proof"] for r in rows]) != probe.SHUFFLE
            or probe.curve.digest([r["proof"][0] for r in rows]) != probe.PANEL
            or [r["baseline"] for r in rows] != prior["constants"][ROWS, 1].tolist()
        ):
            raise ValueError("unmatched tasks, constants, permutation or weights")
        states = [[r["proof"][3][k] for k in STATES] for r in rows]
        lookup = errors([r["lookup"] for r in rows])
        if not np.array_equal(lookup, values.setdefault("lookup", lookup)):
            raise ValueError("different lookup across runs")
        values[label] = errors([r["model"] for r in rows])
        movement[label] = checked_motion([r["movement"] for r in rows])
    with out.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS + SHIFT)
        for i, key in enumerate(KEYS):
            numeric = [float(x) for name in ("lookup", *LABELS) for x in values[name][i]]
            writer.writerow([*key, *states[i], *numeric, *(float(movement[k][i]) for k in LABELS)])
    digest = curves.sha(out)
    analyze(folder, pin, out, digest)
    return digest


def paired(delta):
    per_task = delta.mean(axis=0).reshape(3, 8)
    indices = np.random.default_rng(36709).integers(8, size=(10000, 3, 8))
    sample = np.take_along_axis(per_task[None], indices, axis=2).mean(axis=(1, 2))
    return dict(
        mean=float(per_task.mean()),
        interval95=np.quantile(sample, [0.025, 0.975]).tolist(),
        seed=delta.mean(axis=1).tolist(),
        task=dict(zip(curves.TASKS, per_task.mean(axis=1).tolist(), strict=True)),
    )


def analyze(folder, pin, path, digest):
    prior = curves.read(folder, pin)
    text = curves.verified(path, digest).decode("ascii")
    reader = csv.reader(io.StringIO(text))
    if next(reader, None) != FIELDS + SHIFT:
        raise ValueError("unexpected columns")
    rows = list(reader)
    if [r[:2] for r in rows] != [[t, str(i)] for t, i in KEYS] or any(
        len(r) != len(FIELDS) + len(SHIFT) for r in rows
    ):
        raise ValueError("unmatched task keys or columns")
    counts = np.asarray([r[2:5] for r in rows], dtype=int)
    pool, changes, unknown = counts.T
    if (
        counts.sum(axis=0).tolist() != [1287, 1251, 4]
        or (counts < 0).any()
        or (changes > pool).any()
        or (unknown + pool > 128).any()
    ):
        raise ValueError("unexpected permutation")
    raw = {
        name: errors([r[j : j + 2] for r in rows])
        for j, name in zip(range(5, len(FIELDS), 2), ("lookup", *LABELS), strict=True)
    }
    baseline = prior["constants"][ROWS, 1]
    movement = {
        key: checked_motion([r[j] for r in rows]) for j, key in enumerate(LABELS, len(FIELDS))
    }

    def skill(loss):
        return (baseline - loss) / (baseline + loss)

    results = {}
    for group, labels in {**PAIRS, "lookup": ("lookup",)}.items():
        intact, shuffled = (skill(np.stack([raw[label][:, j] for label in labels])) for j in (0, 1))
        item = dict(
            intact=float(intact.mean()),
            shuffled=float(shuffled.mean()),
            use=paired(intact - shuffled),
        )
        if group != "lookup":
            capped = skill(np.stack([prior[label][ROWS, 3] for label in labels]))
            item.update(capped=float(capped.mean()), cap=paired(intact - capped))
            shift = np.stack([movement[k] for k in labels]).reshape(len(labels), 3, 8)
            item["movement"] = dict(
                zip(curves.TASKS, shift.mean(axis=(0, 2)).tolist(), strict=True)
            )
        results[group] = item
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--manifest", required=True, help="published digest of the curve manifest")
    parser.add_argument("--file", type=Path, required=True)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--digest", help="SHA256 of published errors")
    choice.add_argument("--run", action="append", nargs=3, metavar=("LABEL", "PATH", "SHA256"))
    args = parser.parse_args()
    pin = args.digest
    if args.run:
        import sys

        from official_reference import no_network

        sys.addaudithook(no_network)
        pin = publish(args.folder, args.manifest, args.run, args.file)
        print("verified", pin)
    print(
        json.dumps(analyze(args.folder, args.manifest, args.file, pin), allow_nan=False, indent=2)
    )
