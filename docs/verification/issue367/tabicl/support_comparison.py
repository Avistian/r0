"""Reproduce the four-length diagnostic from the public loss tables, with only NumPy."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

LENGTHS = (192, 768, 1536, 3072)
TASKS = ("binary", "multiclass", "regression")
SIGNAL = ("tree", "dense", "rare", "clusters", "tails", "masked")
KEYS = [(t, f, i) for t in TASKS for f in (*SIGNAL, "null") for i in range(8)]
COLUMNS = ["task", "family", "draw", *(f"e{i}" for i in LENGTHS)]
PAIRS = {
    "start": ("v2-search-repeat-a", "v2-search-repeat-b"),
    "fixed": ("v2-context-fixed-a", "v2-context-fixed-b"),
    "varied": ("v2-context-varied-a", "v2-context-varied-b"),
    "released": ("released",),
    "new-fixed": ("v2-new-fixed-a", "v2-new-fixed-b"),
    "new-varied": ("v2-new-varied-a", "v2-new-varied-b"),
}
PANEL = "81dd2d6f6bc4a2cdacb98e778665212ea0d0a67bb2bfb69e18a3ff5f113b4fa4"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"changed evidence in {path.name}")
    return raw


def groups(labels):
    selected = {}
    for name, pair in PAIRS.items():
        if not name.startswith("new-") or set(pair) & set(labels):
            selected[name] = pair
    if {s for ss in selected.values() for s in ss} != set(labels):
        raise ValueError("unmatched or incomplete run pair")
    return selected


def write_errors(path, losses):
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(COLUMNS)
        for key, errors in zip(KEYS, losses, strict=True):
            writer.writerow([*key, *(repr(float(v)) for v in errors)])
    if not np.array_equal(losses, read_errors(path, sha(path))):
        raise ValueError("losses did not round trip")


def read_errors(path, digest):
    data = csv.reader(io.StringIO(verified(path, digest).decode("ascii")))
    if next(data, None) != COLUMNS:
        raise ValueError("different loss columns")
    rows = list(data)
    if [r[:3] for r in rows] != [[t, f, str(i)] for t, f, i in KEYS]:
        raise ValueError("different panel keys")
    if any(len(r) != len(COLUMNS) for r in rows):
        raise ValueError("different loss columns")
    values = np.asarray([r[3:] for r in rows], dtype=float)
    classification = [task != "regression" for task, _, _ in KEYS]
    if (
        not np.isfinite(values).all()
        or np.any(values < 0)
        or np.any(values[classification] > 2.00001)
        or (path.stem == "constants" and np.any(values == 0))
    ):
        raise ValueError("invalid loss")
    return values


def read(folder, digest):
    manifest = json.loads(verified(folder / "manifest.json", digest))
    runs = manifest["runs"]
    groups(runs)
    if manifest["panel"] != PANEL or manifest["lengths"] != list(LENGTHS):
        raise ValueError("different diagnostic")
    records = {"constants": read_errors(folder / "constants.csv", manifest["constants"])}
    for label, item in runs.items():
        records[label] = read_errors(folder / (label + ".csv"), item["csv"])
    return records


def paired(fixed, varied):
    """Arrays are seed by task by mechanism by draw by length, excluding null tasks."""
    delta = varied - fixed
    diff = delta[..., 3] - delta[..., 1]
    # The seeds are paired on every draw. Reuse its index for all four measurements.
    effect = diff.mean(axis=0)
    rng = np.random.default_rng(36709)
    index = rng.integers(8, size=(10000, 3, 6, 8))
    resampled = np.take_along_axis(effect[None], index, axis=3).mean(axis=(1, 2, 3))
    return dict(
        mean=float(effect.mean()),
        interval95=np.quantile(resampled, [0.025, 0.975]).tolist(),
        seed=diff.mean(axis=(1, 2, 3)).tolist(),
        task=dict(zip(TASKS, effect.mean(axis=(1, 2)).tolist(), strict=True)),
        mechanism=dict(zip(SIGNAL, effect.mean(axis=(0, 2)).tolist(), strict=True)),
        advantage=delta.mean(axis=(0, 1, 2, 3)).tolist(),
        draws_positive=int(np.sum(effect > 0)),
    )


def by_task(data):
    return dict(zip(TASKS, data.mean(axis=1).tolist(), strict=True))


def summarize(records):
    pairs = groups(set(records) - {"constants"})
    constants = records["constants"].reshape(3, 7, 8, 4)
    baseline = constants[..., 1:2]
    models = {}
    signal = {}
    for name, labels in pairs.items():
        loss = np.stack([records[label].reshape(3, 7, 8, 4) for label in labels])
        scores = (baseline - loss) / (baseline + loss)
        signal[name] = scores[:, :, :6]
        average = signal[name].mean(axis=0)
        own = (constants - loss) / (constants + loss)
        models[name] = dict(
            signal=average.mean(axis=(0, 1, 2)).tolist(),
            seed=signal[name].mean(axis=(1, 2, 3)).tolist(),
            task=by_task(average.mean(axis=1)),
            mechanism=dict(zip(SIGNAL, average.mean(axis=(0, 2)).tolist(), strict=True)),
            own_constant=own[:, :, :6].mean(axis=(0, 1, 2, 3)).tolist(),
            null_skill=scores[:, :, 6].mean(axis=(0, 1, 2)).tolist(),
            null_loss=by_task(loss[:, :, 6].mean(axis=0)),
        )
    for values in models.values():
        values["gap"] = (np.array(models["released"]["signal"]) - values["signal"]).tolist()
    contrasts = {"familiar": paired(signal["fixed"], signal["varied"])}
    if "new-fixed" in signal and "new-varied" in signal:
        contrasts["new"] = paired(signal["new-fixed"], signal["new-varied"])
    return dict(
        lengths=LENGTHS,
        scores=models,
        paired=contrasts,
        null_baseline=by_task(constants[:, 6]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--digest", required=True, help="published SHA256 of manifest.json")
    args = parser.parse_args()
    print(json.dumps(summarize(read(args.folder, args.digest)), allow_nan=False, indent=2))
