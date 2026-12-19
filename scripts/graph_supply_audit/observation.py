"""Cross-check the #367 context-only mask policy against its selected synthetic bank.

This offline audit needs the original operator artifacts. Nothing in this
file is loaded in a production worker. Supply the archived reference
modules via PYTHONPATH to reuse their feature and target decoders.
"""

import argparse
import hashlib
import io
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from graph_supply import observation as obs

from . import report

CATALOG = Path(__file__).resolve().parents[2] / "docs/verification/issue367/tabicl/context-catalog"


def verified(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"mismatched synthetic receipt {path.name}")
    return raw


def reference(root):
    # Link by the actual base or masked presentation. Some wide files
    # were published with the display label "supplement".
    inputs = json.loads((CATALOG / "context-replay.json").read_bytes())["inputs"]
    by_id = {}
    for arm, record in inputs.items():
        rows = verified(root / "context-redraw-v2" / arm / "rows.jsonl", record["rows_sha256"])
        for entry in map(json.loads, rows.splitlines()[1:]):
            for k in ("base", "variant"):
                if k not in entry or "identity" not in entry[k]:
                    continue
                key = entry[k]["identity"]
                if key in by_id:
                    raise ValueError("ambiguous synthetic presentation")
                by_id[key] = (arm, entry["base"], k == "variant")
    selection = json.loads((CATALOG / "selection.json").read_bytes())["populations"][
        "search-repeat"
    ]
    manifest = verified(root / "context-grid-1/search-index.json", selection["index_sha256"])
    return [(row, *by_id[row["identity"]]) for row in json.loads(manifest)]


def decode(raw):
    from walkthrough_inputs import numeric, response

    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].tobytes())
        cat = [f["kind"] == "categorical" for f in meta["features"]]
        values = numeric(archive["values"], archive["tags"], meta["strings"], cat)
        classes, _, labels = response(meta["context_targets"], meta["classes"], meta["task_type"])
    if meta["context_count"] != 3072 or len(values) != 4096:
        raise ValueError("unexpected source dimensions")
    return values, labels, cat, classes


def inspect(root, item):
    row, arm, base, changed = item
    name = base["identity"] + ".npz"
    path = root / "bank" / arm / "ready" / name
    if not path.exists():
        path = root / "trim" / arm / "ready" / name
    raw = verified(path, base["sha256"])
    values, y, cat, k = decode(raw)
    n = len(y)
    context = values[:n]
    missing = bool(np.isnan(context).any())
    start = time.process_time()
    key = obs.context_key(context, y, sum(cat), k)
    policy = obs.variant(key) if arm in ("fresh", "history", "nine-wide") and not missing else None
    masked = obs.apply(values, cat, n, policy) if policy else values
    elapsed = time.process_time() - start
    if (
        key != base["selection_sha256"]
        or bool(policy) != changed
        or missing != bool(base["support_missing"])
        or k != base["classes"]
    ):
        raise ValueError(f"mismatched observation for {name}")
    if changed:
        variant = root / "context-redraw-v2" / arm / "ready" / (row["identity"] + ".npz")
        x, targets, schema, classes = decode(verified(variant, row["sha256"]))
        if (
            not np.array_equal(masked, x, equal_nan=True)
            or not np.array_equal(targets, y)
            or schema != cat
            or classes != k
        ):
            raise ValueError("different masked presentation")
    elif row["sha256"] != base["sha256"]:
        raise ValueError("different unaltered presentation")
    return Counter(
        tables=1,
        keys_matched=1,
        missing_before=int(missing),
        added=int(changed),
        random=int(changed and policy.mode == "random"),
        conditional=int(changed and policy.mode == "conditional"),
        missing_after=int(np.isnan(masked[:n]).any()),
        categorical=int(any(cat)),
        columns=len(cat),
        wide=int(len(cat) > 64),
        cpu_s=elapsed,
    )


def run(root, out):
    cohort = reference(root)
    rows = {name: Counter() for name in sorted({arm for _, arm, _, _ in cohort})}
    for i, item in enumerate(cohort, 1):
        rows[item[1]].update(inspect(root, item))
        if i % 1000 == 0:
            print(f"stage=observation checked={i}/{len(cohort)}", flush=True)
    total = Counter()
    for data in rows.values():
        total.update(data)
    if (total["tables"], total["added"], total["missing_after"]) != (10000, 404, 1115):
        raise ValueError("unexpected frozen observations")
    out.mkdir(exist_ok=False, parents=True)
    report._write(
        out, "observed-stock", [dict(arm=k, **v) for k, v in (*rows.items(), ("all", total))]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.root, a.out)
