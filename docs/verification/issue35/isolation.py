"""Remove or change every other query while holding the first query and all support fixed."""

import argparse
import csv
from pathlib import Path

import torch
from architecture35 import audit, evaluate, evidence, frozen, monitors, stability, train

from r0.modules import model


@torch.inference_mode()
def measure(head, x, support):
    def first(values):
        raw = head.forward_prepared_tables(values, support, schedule=train.schedule(values.size(1)))
        return raw[0, 0].clone()

    k = support.size(1) + 1
    if k >= x.size(1):
        raise ValueError("need at least two queries")
    full = first(x)
    altered = x.clone()
    altered[:, k:] = 0
    erased = first(altered)
    alone = first(x[:, :k])
    if not torch.isfinite(full).all() or not torch.isfinite(alone).all():
        raise ValueError("nonfinite prediction")
    if not torch.equal(full, erased):
        raise ValueError("prediction depends on unrelated query features")
    return dict(erased=0, removed=(full - alone).abs().max().item())


def run(root, release):
    survey = audit.read(release / "survey.json")
    with (release / "identities.csv").open() as file:
        expected = evidence.check_snapshots(list(csv.DictReader(file)), survey["steps"], "medium")
    cache = root / "prepared"
    entries = monitors.verify(cache)
    data = frozen.read(cache / "monitor.bin", monitors.DATA, "cpu")
    cases = {}
    for entry in entries:
        cases.setdefault(stability.kind(entry[-1]), entry)
    if set(cases) != set(monitors.COUNTS):
        raise ValueError("missing intervention case")
    for arm, seed in evidence.keys("medium"):
        recipe = train.Recipe.qualified(arm, seed, survey)
        (folder,) = [
            p.parent
            for p in (root / "cloud").glob(f"medium-muon-{arm}-{seed}-*/result.json")
            if audit.read(p).get("step") == recipe.steps and not audit.read(p)["exit_code"]
        ]
        net = evaluate.load(recipe, folder, recipe.steps)
        if model.weight_fingerprint(net) != expected[arm, seed]:
            raise ValueError("isolation weights differ from the released checkpoint")
        for task, entry in cases.items():
            head = net.regression if task == "regression" else net.classification
            x, support, _ = frozen.unpack(data, entry)
            yield dict(arm=arm, seed=seed, task=task, **measure(head, x, support))


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "release", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    rows = list(run(args.root, args.release))
    evidence.write_csv(args.out, rows)
    print("comparisons", len(rows), "max difference", max(r["removed"] for r in rows))
