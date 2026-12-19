"""One prediction per representation on a new local synthetic development draw."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from audit_typed_graph import stream
from check_released_panels import frozen
from compare_reference import digest
from context_study import read
from graph_holdout import score, separate, window
from mixture367 import blend_schedule, tabicl_train, tabicl_transfer
from mixture367 import mixture_schedule as schedules
from official_reference import no_network
from source_effect import record

from r0.modules import model

FAMILIES = {
    "released": (),
    "paper-v2-10000": (),
    "paper-v2-native45": ("10000",),
    "paper-v2-history-nine": ("10000",),
    "paper-v2-typed": ("10000",),
    **{f"paper-v2-{name}": ("10000", "typed") for name in blend_schedule.VERSIONS},
    "cpu-v2-10000": (),
    "cpu-v2-typed": ("10000", "codes"),
    "cpu-v2-codes": (),
}


def checkpoint(root, label):
    if label == "released":
        return read(Path(__file__).with_name("retention-study.json"))["reports"][label][
            "fingerprint"
        ], None
    family, _, letter = label.rpartition("-")
    if family not in FAMILIES or family == "released" or letter not in ("a", "b"):
        raise ValueError("unexpected graph comparison")
    scale, mix = family.split("-v2-")
    if mix in blend_schedule.VERSIONS:
        # Reuse the development study's exact publication and checkpoint checks.
        import matched_scores

        key = read(root / "selected" / "audit.json")["seal"]
        seal = matched_scores.freeze.read_seal(root / "frozen", key)
        _, info = matched_scores.training(root, seal, key, mix, letter)
    else:
        _, info = record(root, scale, mix, letter)
    return info["exports"][10000], info


def predictor(root, run, label, tasks):
    expected, info = checkpoint(root, label)
    if info is None:
        if run is not None:
            raise ValueError("released weights have no local training path")
        net, actual = frozen(root)
        if expected != actual:
            raise ValueError("different reference")
    else:
        if run is None:
            raise ValueError("missing local checkpoint")
        net, plan, metadata = tabicl_transfer.load_run(run)
        if (
            metadata["spec"] != info["spec"]
            or metadata["fingerprint"] != expected
            or metadata["schedule_sha256"] != info["schedule"]
            or metadata["extensions"]
        ):
            raise ValueError("different model or training schedule")
        separate(tasks, plan["training"] + plan["validation"] + plan["balanced_validation"])
    if model.weight_fingerprint(net) != expected:
        raise ValueError("unexpected weights")
    return net.eval(), expected


def population(root):
    path = root / "graph-held"
    audit = read(path.with_suffix(".json"))
    header, outcomes, tasks = stream(path)
    if (
        audit["split"] != "synthetic development"
        or audit["diagnostic_only"] is not True
        or audit["header"] != header
        or audit["outcomes"] != outcomes
        or audit["selection_sha256"] != digest(path / "selection.jsonl")
        or audit["scored_queries"] != 49152
        or audit["scored_windows"] != 192
    ):
        raise ValueError("unverified development draw")
    separate(tasks, [])
    return tasks


def description(row, req):
    return dict(
        identity=row["identity"],
        slot=req.slot,
        window=window(req.slot),
        width=req.width,
        quarters=req.quarters,
        task=req.task,
    )


@torch.inference_mode()
def measure(root, run, label):
    tasks = population(root)
    net, expected = predictor(root, run, label, tasks)
    start = time.monotonic()
    rows = []
    for i, (row, req) in enumerate(tasks, 1):
        info = description(row, req)
        view, targets = tabicl_train.sample(
            root / "graph-held", dict(row, window=info["window"]), 768, 256
        )
        cat = [i for i, f in enumerate(view.features) if f.kind == "categorical"]
        levels = [len(np.unique(view.values[:768, j])) for j in cat]
        if (
            len(targets) != 256
            or view.task_type != req.task
            or len(view.classes) != req.classes
            or bool(cat) != bool(req.quarters)
        ):
            raise ValueError("unexpected graph inputs")
        losses = score(net, view, targets, req.seed)
        rows.append(
            dict(
                **info,
                category_columns=len(cat),
                max_support_levels=max(levels, default=0),
                **losses,
            )
        )
        if i % 8 == 0:
            print(
                f"stage=graph_development model={label} tables={i}/{len(tasks)} "
                f"elapsed_seconds={time.monotonic() - start:.1f}",
                flush=True,
            )
    if model.weight_fingerprint(net) != expected:
        raise ValueError("training during development")
    return dict(
        diagnostic_only=True,
        split="synthetic development",
        fingerprint=expected,
        predictor=label,
        receipt_sha256=digest(root / "graph-held.json"),
        panel_sha256=schedules.digest([description(*t) for t in tasks]),
        rows=rows,
    )


if __name__ == "__main__":
    sys.addaudithook(no_network)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = measure(args.root, args.run, args.label)
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
