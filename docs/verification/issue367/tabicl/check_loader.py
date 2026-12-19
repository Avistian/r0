"""Check the full training split and take backward passes on its query-only classes."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from mixture367 import mixture_schedule, tabicl_train


def check(pool):
    spec = dict(
        profile="small",
        task="shared",
        mixture="native,history,nine-wide,equal-weight",
        init="labels",
        seed=36701,
        steps=1536,
        batch=4,
        context=3072,
        queries=1024,
        validation=64,
        schedule_version=2,
    )
    plan = mixture_schedule.manifest(pool, spec)
    counts = Counter()
    missing = 0
    affected = []
    learner = tabicl_train.build(spec, "cpu")
    for i, record in enumerate(plan["training"]):
        view, targets = tabicl_train.sample(pool, record, 3072, 1024)
        assert len(targets) == len(view.query_ids) == 1024
        assert view.context_count == 3072
        counts[record["arm"]] += 1
        if view.classes:
            assert set(targets) <= set(view.classes)
            observed = set(view.context_targets)
            missing += bool(set(view.classes) - observed)
            if set(targets) - observed:
                learner.zero_grad(set_to_none=True)
                prediction = learner(view)
                loss = tabicl_train.objective(prediction, targets, spec["task"])
                assert torch.isfinite(loss)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    learner.parameters(), 1, error_if_nonfinite=True
                )
                assert norm > 0
                affected.append(
                    dict(
                        index=i,
                        identity=record["identity"],
                        arm=record["arm"],
                        width=view.feature_count,
                        query_only=sum(y not in observed for y in targets),
                        loss=float(loss.detach()),
                        gradient_norm=float(norm),
                    )
                )
                del prediction, loss
        if (i + 1) % 1024 == 0:
            print(i + 1, counts, flush=True)
    assert counts == dict.fromkeys(mixture_schedule.ARMS, 1536)
    return dict(
        schedule_sha256=mixture_schedule.digest(plan),
        counts=counts,
        missing=missing,
        affected=affected,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    torch.set_num_threads(1)
    report = check(args.pool)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
