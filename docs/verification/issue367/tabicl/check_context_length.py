"""Score a single checkpoint on the original validation inputs with more context."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import torch
from mixture367 import mixture_schedule as schedules
from mixture367 import tabicl_train as train
from mixture367.mixture_validation import constant_error, metric

from r0.modules import model


def score(root, run):
    torch.set_num_threads(1)
    report = json.loads((run / "validation-check.json").read_bytes())
    net = model.load_tabicl(run / "inference.npz").eval()
    assert model.weight_fingerprint(net) == report["fingerprint"]
    plan = schedules.manifest(root, report["spec"])
    assert schedules.digest(plan) == report["schedule_sha256"]
    rows = defaultdict(list)
    with torch.inference_mode():
        for index, row in enumerate(plan["validation"]):
            v, y = train.sample(root, row, 96, 32)
            w, z = train.sample(root, row, 3072, 1024)
            assert v.classes == w.classes
            assert v.query_ids == w.query_ids[:32]
            assert y == z[:32]
            short = net(v)
            full = net(w)
            if v.classes:
                truth = torch.tensor([v.classes.index(x) for x in y])
                truth = torch.nn.functional.one_hot(truth, len(v.classes))
                paired = float((full.values[:32] - truth).square().sum(1).mean())
            else:
                truth = torch.tensor(y, dtype=torch.float64)
                paired = math.sqrt(
                    float((((full.values[:32, 0] - truth) / short.target_scale) ** 2).mean())
                )
            rows[v.task_type].append(
                [metric(short, y), paired, metric(full, z), constant_error(w, z, full)]
            )
            if index % 8 == 7:
                print(index + 1, flush=True)
    summary = {t: list(map(fmean, zip(*group, strict=True))) for t, group in rows.items()}
    for t, v in summary.items():
        assert abs(v[0] - report["context"]["summary"][t]["aligned"]) < 1e-8
    d = dict(fingerprint=report["fingerprint"], metrics=summary)
    return d


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    result = score(args.pool, args.run)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(result, flush=True)
