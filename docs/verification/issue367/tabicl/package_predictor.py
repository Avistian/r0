"""Build a reproducible offline inference archive from a verified paper-size run."""

import argparse
import hashlib
import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile, ZipInfo

import torch
from mixture367 import modal_reference, tabicl_transfer

from r0.modules.episodes import Feature, PredictorView, Row

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]


def encode(value):
    return (json.dumps(value, allow_nan=False, sort_keys=True, indent=2) + "\n").encode()


def example(task):
    """Fixed, invented data. Queries never include outcomes."""
    labels = {"binary": ("left", "right"), "multiclass": ("south", "east", "west")}
    classes = labels.get(task, ())
    rows = []
    targets = []
    for i in range(72):
        x = (int(i * 29 % 73) - 36) / 12
        level = ("oak", "elm", "pine")[i % 3]
        rows.append(Row(f"row-{i}", (x, level)))
        if task == "binary":
            targets.append(classes[int(x > 0)])
        elif task == "multiclass":
            targets.append(classes[i % 3])
        else:
            targets.append(1.0 + 2.0 * x)
    return PredictorView(
        task,
        (Feature("value", "continuous"), Feature("plant", "categorical")),
        tuple(rows),
        tuple(targets),
        (Row("first", (-2.0, "oak")), Row("second", (1.5, "elm")), Row("third", (0.4, "pine"))),
        classes,
        "declared" if classes else None,
    )


def sources():
    files = {
        "LICENSE": REPO / "LICENSE",
        "README.md": HERE / "offline.md",
        "predict.py": REPO / "scripts/mixture367/tabicl_predict.py",
    }
    modules = (
        "r0/__init__.py",
        "r0/modules/__init__.py",
        "r0/modules/model",
        "r0/modules/episodes",
    )
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--", *modules], cwd=REPO / "src"
    ).decode()
    for path in paths.split("\0"):
        if path.endswith(".py"):
            files[path] = REPO / "src" / path
    if any(path.is_symlink() or not path.is_file() for path in files.values()):
        raise ValueError("unexpected source file")
    return files


def build(run, condition, out):
    torch.set_num_threads(1)
    net, _, info = tabicl_transfer.load_run(run)
    spec = modal_reference.spec(condition)
    receipt = json.loads((run / "measurement.json").read_bytes())
    manifest = json.loads((run / "manifest.json").read_bytes())
    if (
        info["spec"] != spec
        or not spec.get("separate_tasks")
        or not spec.get("v2_layout")
        or receipt["status"] != "MEASURED"
        or receipt["fingerprint"] != info["fingerprint"]
        or receipt["steps"] != spec["steps"]
        or receipt["steps"] < 2500
    ):
        raise ValueError("expected a matching completed run")
    paths = sources()
    for key in ("classification.npz", "regression.npz"):
        path = run / key
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != manifest[key]:
            raise ValueError("changed inference export")
        paths[key] = path

    entries = {"predictor.json": encode(dict(condition=condition, diagnostic_only=True, **info))}
    with torch.inference_mode():
        for task in ("binary", "multiclass", "regression"):
            view = example(task)
            output = net(view)
            entries[f"{task}.json"] = encode(asdict(view))
            expected = dict(query_ids=output.query_ids)
            if output.classes:
                expected.update(
                    classes=output.classes,
                    probabilities=output.values.tolist(),
                    predictions=[output.classes[i] for i in output.values.argmax(-1).tolist()],
                )
            else:
                expected.update(predictions=output.values[:, 0].tolist())
            entries[f"{task}-expected.json"] = encode(expected)

    hashes = []
    with ZipFile(out, "x", compression=ZIP_STORED) as archive:
        for name in sorted((*entries, *paths)):
            raw = entries[name] if name in entries else paths[name].read_bytes()
            hashes.append(f"{hashlib.sha256(raw).hexdigest()}  {name}\n")
            archive.writestr(ZipInfo(name), raw)
        archive.writestr(ZipInfo("SHA256SUMS"), "".join(hashes))
    with out.open("rb") as stream:
        print(hashlib.file_digest(stream, "sha256").hexdigest(), out.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", required=True, choices=modal_reference.CONDITIONS)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    build(args.run, args.condition, args.out)
