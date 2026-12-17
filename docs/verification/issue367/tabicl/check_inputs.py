"""Count typed features and missing cells in eligible sources or local evaluation inputs."""

import argparse
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
from input_quality import audit
from mixture367 import mixture_schedule as schedules
from mixture367.evaluate_arena import PANEL

from r0.modules import comparison


def update(counts, kinds, missing):
    counts["tables"] += 1
    counts["features"] += len(kinds)
    counts["tables_with_categorical"] += int("categorical" in kinds)
    counts["tables_with_missing"] += int(missing)
    for k in kinds:
        counts["features_" + k] += 1


def synthetic(root):
    pools, _ = schedules.read_pools(root)
    result = {}
    for arm, records in schedules.eligible(pools, "shared", range(86, 94)).items():
        counts = Counter()
        for i, row in enumerate(records, 1):
            payload = (root / arm / "pool/ready" / (row["identity"] + ".npz")).read_bytes()
            if hashlib.sha256(payload).hexdigest() != row["sha256"]:
                raise ValueError("unexpected synthetic payload")
            with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
                metadata = json.loads(archive["metadata"].tobytes())
                kinds = [f["kind"] for f in metadata["features"]]
                tags = archive["tags"]
                if metadata["episode_id"] != row["identity"] or tags.shape != (4096, len(kinds)):
                    raise ValueError("unexpected synthetic schema")
                update(counts, kinds, np.any(tags == 0))
                audit(row, metadata, kinds, archive["values"], tags, counts)
            if i % 1000 == 0:
                print(arm, i, dict(counts), flush=True)
        result[arm] = dict(counts)
    return result


def development(root):
    counts = Counter()
    for spec in comparison.arena_panel(PANEL):
        table = comparison.arena_table(root, spec)
        view = table.episode.predictor_view()
        kinds = [f.kind for f in view.features]
        missing = any(v is None for row in view.context + view.queries for v in row.values)
        update(counts, kinds, missing)
        counts["tables_with_categorical_or_missing"] += int(missing or "categorical" in kinds)
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pool", type=Path)
    source.add_argument("--tables", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = synthetic(args.pool) if args.pool else development(args.tables)
    print(report, flush=True)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
