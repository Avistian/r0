"""Link the verified graph draw to the views loaded by each paper-size training run."""

import argparse
import sys
from pathlib import Path

from check_windows import trace
from compare_reference import digest
from context_study import read
from encoding_study import save
from mixture367 import mixture_schedule as schedules
from mixture367 import modal_reference, training_windows, typed_remote
from official_reference import no_network
from paper_learning import SEEDS
from train_candidate import audit, candidate_spec


def check_counts(counts, views):
    """Match physical feature totals and the effective classification mix at the model."""
    physical = ("features", "categorical_features", "categorical_tables", "tables")
    expected = {key: counts[key] * 4 for key in physical}
    expected.update({k: counts[k + "_views"] for k in ("binary", "multiclass", "regression")})
    expected.update(
        wide_above_64=0, context_rows=counts["context_rows"], queries=counts["query_targets"]
    )
    if any(views.get(key) != value for key, value in expected.items()):
        raise ValueError("graph coverage differs between publication and training")


def study(pool, run, letter):
    data = read(run / "audit.json")
    spec = modal_reference.spec(f"v2-typed-{letter}")
    receipt = read(pool / "receipt.json")
    plan = schedules.manifest(pool, spec)
    small = candidate_spec(receipt, letter)
    expected = audit(small, schedules.manifest(pool, small), receipt)
    if (
        data["spec"] != spec
        or spec["seed"] != SEEDS[letter]
        or spec["graph_index"] != receipt["index_sha256"]
        or data["schedule"] != plan
        or read(run / "schedule.json") != plan
        or data["schedule_sha256"] != expected["schedule_sha256"]
        or any(data[k] != v for k, v in typed_remote.summary(plan, spec).items())
    ):
        raise ValueError("unmatched graph inputs across scales")
    check_counts(receipt["accepted"], data["training_views"])
    stats = trace(pool, data, training_windows.sources(plan["training"], spec))
    if any(
        stats[k] != expected[k] for k in ("training_order", "training_counts", "schedule_sha256")
    ):
        raise ValueError("training exposure changed")
    return dict(
        diagnostic_only=True,
        index_sha256=spec["graph_index"],
        publication_sha256=digest(pool / "receipt.json"),
        **stats,
    )


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--letter", choices=SEEDS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, study(args.pool, args.run, args.letter))
