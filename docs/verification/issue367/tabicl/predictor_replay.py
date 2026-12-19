"""Replay a verified offline predictor on the same local development inputs."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile

import package_predictor
import torch
from mixture367 import tabicl_queries as queries
from mixture367 import typed_remote
from mixture367.evaluate_arena import PANEL

from r0.modules import comparison

TASKS = ("binary", "multiclass", "regression")
ENTRY = """
import runpy, sys
from pathlib import Path
def offline(event, args):
    if event in ("socket.connect", "socket.bind", "socket.getaddrinfo", "socket.sendto"):
        raise PermissionError("offline predictor replay")
sys.addaudithook(offline)
sys.path.insert(0, str(Path.cwd()))
sys.argv[0] = 'predict.py'
runpy.run_path('predict.py', run_name='__main__')
for name, mod in sys.modules.items():
    if name == 'r0' or name.startswith('r0.'):
        if not Path(mod.__file__).resolve().is_relative_to(Path.cwd()):
            raise RuntimeError("loaded a module outside the archive")
"""


def encode(view):
    payload = asdict(view)
    allowed = {
        "task_type",
        "features",
        "context",
        "context_targets",
        "queries",
        "classes",
        "class_provenance",
    }
    if set(payload) != allowed or any(
        set(r) != {"id", "values"} for r in payload["context"] + payload["queries"]
    ):
        raise ValueError("unexpected inference fields")
    return json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()


def check(actual, expected):
    ids, classes = expected["query_ids"], expected["classes"]
    y = expected["values"]
    if actual["query_ids"] != ids or len(ids) != len(y):
        raise ValueError("different query order")
    if classes:
        labels = [classes[row.index(max(row))] for row in y]
        if (
            actual["classes"] != classes
            or actual["probabilities"] != y
            or actual["predictions"] != labels
        ):
            raise ValueError("different classification output")
    else:
        q = actual["quantiles"]
        if (
            actual["predictions"] != y
            or actual["levels"] != [i / 1000 for i in range(1, 1000)]
            or len(q) != len(ids)
            or any(len(row) != 999 for row in q)
            or [[row[49], row[949]] for row in q] != expected["bounds"]
        ):
            raise ValueError("different regression output")


def unpack(path, expected, target):
    """Check all program files against the checkout and only copy known members."""
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("unapproved archive digest")
        f.seek(0)
        with ZipFile(f) as z:
            code = package_predictor.sources()
            needed = set(code) | {"classification.npz", "regression.npz", "predictor.json"}
            allowed = (
                needed
                | {"SHA256SUMS"}
                | {k + suffix + ".json" for k in TASKS for suffix in ("", "-expected")}
            )
            if len(z.namelist()) != len(allowed) or set(z.namelist()) != allowed:
                raise ValueError("unexpected predictor files")
            for k, original in code.items():
                if z.read(k) != original.read_bytes():
                    raise ValueError("different predictor source")
            for k in sorted(needed):
                z.extract(k, target)
            return json.loads(z.read("predictor.json"))


def predict(folder, view):
    # A fresh interpreter starts in the extracted archive. The view travels over
    # a pipe. Neither the query answers nor a path to the panel goes to the CLI.
    args = [sys.executable, "-IB", "-c", ENTRY, "--weights", ".", "--input", "/dev/stdin"]
    if not view.classes:
        args.append("--quantiles")
    reply = subprocess.run(args, cwd=folder, input=encode(view), capture_output=True, check=True)
    return json.loads(reply.stdout)


def choices():
    """Include the second draw only after it has a separate registered index."""
    return (
        "10000",
        *(
            name.removeprefix("v2-").removesuffix("-a")
            for name in typed_remote.BASES
            if name.endswith("-a")
        ),
    )


def replay(root, tables, name, sha256, *, sample=False):
    torch.set_num_threads(1)
    condition = "v2-" + name + "-a"
    label = "paper-" + condition
    path = root / f"r0-56M-{condition}.zip"
    dev = (root / f"{label}-dev.json").read_bytes()
    report = json.loads(dev)
    panel = comparison.arena_panel(PANEL)
    if (
        len(panel) != 48
        or len({d.did for d in panel}) != 48
        or report["split"] != "development"
        or report["diagnostic_only"] is not True
    ):
        raise ValueError("expected the local development panel")
    counts, totals = Counter(), Counter()
    with tempfile.TemporaryDirectory() as output:
        folder = Path(output)
        meta = unpack(path, sha256, folder)
        if (
            meta.pop("condition") != condition
            or meta.pop("diagnostic_only") is not True
            or meta["spec"]["seed"] != 36701
            or meta["spec"]["steps"] != 10000
            or set(meta) != {"extensions", "fingerprint", "spec", "schedule_sha256"}
            or any(meta[k] != report[k] for k in meta)
        ):
            raise ValueError("different predictor and retained development run")
        records = queries.read(root / f"{label}-private.json", meta, report["private_sha256"])
        for spec, row, expected in zip(panel, report["rows"], records, strict=True):
            task = row["task"]
            if sample and counts[task]:
                continue
            table = comparison.arena_table(tables, spec)
            if queries.dataset(table, None, saved=expected)[0] != row:
                raise ValueError("unverified development prediction")
            view = table.episode.predictor_view()
            check(predict(folder, view), expected)
            counts[task] += 1
            totals[task] += len(view.query_ids)
            print("verified", counts.total(), "tables", totals.total(), "queries", flush=True)
    if sample:
        if counts != {k: 1 for k in TASKS}:
            raise ValueError("incomplete sample")
    elif counts != dict(binary=29, multiclass=7, regression=12) or totals.total() != 40837:
        raise ValueError("unexpected panel counts")
    return dict(
        split="development",
        diagnostic_only=True,
        condition=condition,
        sample=sample,
        datasets=dict(counts),
        queries=dict(totals),
        archive_sha256=sha256,
        report_sha256=hashlib.sha256(dev).hexdigest(),
        schedule_sha256=meta["schedule_sha256"],
        fingerprint=meta["fingerprint"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--name", choices=choices(), required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    summary = replay(args.root, args.tables, args.name, args.sha256, sample=args.sample)
    with args.out.open("x") as stream:
        stream.write(json.dumps(summary, indent=2, allow_nan=False) + "\n")
