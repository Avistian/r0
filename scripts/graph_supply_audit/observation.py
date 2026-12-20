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


BANK_INPUTS = {
    "rare": "c75ae7ede7615de2d70341369ff17bcebcdd0167a18ec3eff7bde179003f7cc9",
    "wide": "a6f49878ae6a00bef44ea3bb0867ddddf5a2f0b3c6eb7909bbd34df9c0789287",
    "supplement": "08b63a3a40e4664be15701c7f493f5008f912984a26b32b2d2b96b2d25681e6d",
}


def templates(root, cohort):
    """Derive the rates from the assigned supplementary requests, before retries."""
    from mixture367 import coverage_policy

    requests = {}
    for family, digest in BANK_INPUTS.items():
        raw = verified(root / "bank" / family / "items.jsonl", digest)
        for r in map(json.loads, raw.splitlines()[1:]):
            key = r["base"]["identity"]
            if key in requests:
                raise ValueError("ambiguous supplementary request")
            requests[key] = coverage_policy.request(r["request"] - coverage_policy.BASE, 0)
    return cells(cohort, requests)


def cells(cohort, requests):
    counts = Counter()
    for _, arm, base, changed in cohort:
        if arm != "fresh" and arm not in BANK_INPUTS:
            continue
        k = base["classes"]
        cell = ("rare" if base["minority"] <= 612 else "other") if k == 2 else k
        column = 0
        if arm in BANK_INPUTS:
            q = requests[base["identity"]]
            if changed or bool(q.rate) != bool(base["support_missing"]):
                raise ValueError("supplementary mask mismatch")
            column = 2 + obs.RATES.index(q.rate) if q.rate else 1
            mode = "none" if not q.rate else "conditional" if column % 2 else "random"
            if mode != q.mode:
                raise ValueError("supplementary mode mismatch")
        counts[cell, column] += 1
    fields = ("fresh", "complete", "random_004", "conditional_025", "random_100", "conditional_260")
    rows = []
    for cell, expected in obs.TEMPLATES.items():
        observed = tuple(counts.pop((cell, i), 0) for i in range(len(fields)))
        if expected != observed:
            raise ValueError(f"unmatched template for {cell}")
        rows.append(dict(cell=cell, **dict(zip(fields, observed, strict=True))))
    if counts:
        raise ValueError("unexpected template cells")
    return rows


def reference(root, *, selected=False):
    """Use base metadata to reconstruct masks or selected metadata for signal checks."""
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
                by_id[key] = (arm, entry[k if selected else "base"], k == "variant")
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
    counts = templates(root, cohort)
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
    report._write(out, "observation-templates", counts)
    report._write(
        out, "observed-stock", [dict(arm=k, **v) for k, v in (*rows.items(), ("all", total))]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.root, a.out)
