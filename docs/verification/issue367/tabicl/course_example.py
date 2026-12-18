"""Generate a small, reproducible in-context lesson from the offline predictor."""

import argparse
import hashlib
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from context_study import TASKS, read
from official_reference import no_network
from package_predictor import example

from r0.modules import model

SIZES = (6, 18, 72)


def transform(value, classes):
    return classes[(classes.index(value) + 1) % len(classes)] if classes else -value


def problem(view, size, alternate):
    if size not in SIZES or size > len(view.context):
        raise ValueError("unexpected context length")
    y = view.context_targets[:size]
    if alternate:
        y = tuple(transform(t, view.classes) for t in y)
    return replace(view, context=view.context[:size], context_targets=y)


def answers(view, alternate):
    def truth(values):
        x, name = values
        if view.task_type == "binary":
            return view.classes[int(x > 0)]
        if view.task_type == "multiclass":
            return view.classes[("oak", "elm", "pine").index(name)]
        return 1 + 2 * x

    def label(row):
        y = truth(row.values)
        return transform(y, view.classes) if alternate else y

    if [label(r) for r in view.context] != list(view.context_targets):
        raise ValueError("wrong lesson labels")
    return [label(r) for r in view.queries]


def check(measured, expected):
    a, b = np.asarray(measured), np.asarray(expected)
    if (
        a.shape != b.shape
        or not np.isfinite(a).all()
        or not np.allclose(a, b, atol=1e-5, rtol=1e-5)
    ):
        raise ValueError("unmatched predictions")
    return float(np.max(np.abs(a - b)))


def predict(net, view):
    output = net(view)
    if output.query_ids != view.query_ids or output.classes != view.classes:
        raise ValueError("unexpected query or output order")
    values = output.values if view.classes else output.values[:, 0]
    return values.tolist()


def verify_files(root, report):
    root = root.resolve(strict=True)
    names = set()
    for entry in (root / "SHA256SUMS").read_text().splitlines():
        checksum, name = entry.split("  ")
        path = root / name
        if (
            name in names
            or Path(name).as_posix() != name
            or Path(name).is_absolute()
            or ".." in Path(name).parts
            or path.resolve() != path
            or not path.is_file()
        ):
            raise ValueError("unexpected example archive entry")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != checksum:
                raise ValueError("changed example or predictor")
        names.add(name)
    required = {"regression.npz", "classification.npz", "predictor.json"}
    required.update(f"{t}{s}.json" for t in TASKS for s in ("", "-expected"))
    if not required <= names:
        raise ValueError("incomplete example export")
    info = read(root / "predictor.json")
    last = report["reservations"][-1]
    if (
        info["diagnostic_only"] is not True
        or report["condition"] != info["condition"]
        or report["steps"] != 10000
        or last["fingerprint"] != info["fingerprint"]
        or report["schedule_sha256"] != info["schedule_sha256"]
        or not last["planned"]
        or last["end"] != report["steps"]
    ):
        raise ValueError("unexpected training report")
    return info


@torch.inference_mode()
def lesson(root, report):
    info = verify_files(root, report)
    results = {}
    differences = []
    torch.set_num_threads(1)
    for task in TASKS:
        base = example(task)
        if base != model.load_predictor_view(root / f"{task}.json"):
            raise ValueError("different packaged example")
        expected = read(root / f"{task}-expected.json")
        net = model.load_tabicl(root / ("classification.npz" if base.classes else "regression.npz"))
        observations = []
        for n in SIZES:
            for alternate in (False, True):
                view = problem(base, n, alternate)
                values = predict(net, view)
                alone = [predict(net, replace(view, queries=(row,)))[0] for row in view.queries]
                differences.append(check(values, alone))
                if n == 72 and not alternate:
                    check(values, expected["probabilities" if view.classes else "predictions"])
                observations.append(
                    dict(
                        size=n,
                        alternate=alternate,
                        labels=view.context_targets[:6],
                        actual=answers(view, alternate),
                        predictions=values,
                    )
                )
        results[task] = dict(classes=base.classes, observations=observations)
    return dict(
        split="invented examples",
        diagnostic_only=True,
        condition=info["condition"],
        fingerprint=info["fingerprint"],
        context=[asdict(r) for r in base.context[:6]],
        queries=[asdict(r) for r in base.queries],
        max_alone_difference=max(differences),
        results=results,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    sys.addaudithook(no_network)
    result = lesson(args.weights, read(args.report))
    with args.out.open("x") as f:
        print(json.dumps(result, allow_nan=False, separators=(",", ":")), file=f)
    print(
        result["condition"],
        "max change when predicting queries alone",
        result["max_alone_difference"],
    )
