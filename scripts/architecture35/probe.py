"""Post-hoc CPU label-permutation control on the paired, unused fourth windows."""

import argparse
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch

from r0.modules import model

from . import audit, evaluate, evidence, frozen, train

HISTORICAL = Path(__file__).parents[2] / "docs/verification/issue367/tabicl/context-catalog"


def sample(meta, steps):
    split = steps * frozen.BATCH
    unused = set(range(len(meta["entries"]))) - set(meta["orders"]["36701"][:split])
    for seed in frozen.SCHEDULES:
        order = meta["orders"][str(seed)]
        if unused != set(order[split:]) or unused.intersection(order[:split]):
            raise ValueError("unmatched unused windows")
    remaining = dict(regression=24, binary=12, multiclass=12)
    indices = []
    for index in np.random.default_rng(35851).permutation(sorted(unused)):
        task = kind(meta["entries"][index][-1])
        if remaining[task]:
            indices.append(int(index))
            remaining[task] -= 1
        if not any(remaining.values()):
            return indices
    raise ValueError("insufficient unused windows")


def kind(classes):
    return "regression" if not classes else ("binary" if classes == 2 else "multiclass")


def shuffle(labels, index):
    rng = torch.Generator().manual_seed(35851 + index)
    return labels[:, torch.randperm(labels.size(1), generator=rng)]


def relative(tensor):
    query = tensor[0, -frozen.QUERIES :].double()
    signal = query.var(0, correction=0).sum()
    return float((signal / query.square().sum(1).mean().clamp_min(1e-30)).sqrt())


def predict(net, x, y, labels, classes):
    trace = {}

    def before(module, args):
        trace["before_icl"] = relative(args[0])

    def after(module, args, value):
        trace["after_icl"] = relative(value)

    first = net.icl[0].register_forward_pre_hook(before)
    last = net.final_norm.register_forward_hook(after)
    try:
        raw = net.forward_prepared_tables(x, y, schedule=train.schedule(x.size(1)))[0].double()
    finally:
        first.remove()
        last.remove()
    if classes:
        values = raw[:, :classes].softmax(-1)
        error = (torch.nn.functional.one_hot(labels[0], classes) - values).square().sum(1).mean()
        spread = (values - values.mean(0)).abs().sum(1).mean() / 2
    else:
        values = raw.mean(1)
        error = (labels[0] - values).square().mean().sqrt()
        scale = labels[0].double().std(correction=0)
        if scale <= 0:
            raise ValueError("constant synthetic regression target")
        spread = values.std(correction=0) / scale
        trace["channel_sd"] = float(raw.var(0, correction=0).mean().sqrt() / scale)
    trace.update(error=float(error), spread=float(spread))
    return trace


def historic(path):
    identity = audit.read(HISTORICAL / "predictor-replay.json")
    if frozen.sha(path) != identity["archive_sha256"]:
        raise ValueError("unexpected #367 reference")
    with tempfile.TemporaryDirectory() as work, zipfile.ZipFile(path) as archive:
        net = train.tasks.Specialists(
            *(
                model.load_tabicl(Path(archive.extract(task + ".npz", work)))
                for task in train.tasks.TASKS
            )
        )
    if model.weight_fingerprint(net) != identity["fingerprint"]:
        raise ValueError("different #367 network")
    return net.eval()


@torch.inference_mode()
def measure(folder, cache, out, *, reference=False):
    torch.set_num_threads(1)
    if reference:
        arm, seed = "historical", 36701
        net = historic(folder)
    else:
        packet = audit.read(folder / "reservation.json")["packet"]
        recipe = train.Recipe.decode(packet["recipe"])
        if recipe.profile != "small" or recipe.steps != 7500:
            raise ValueError("expected the small screen only")
        arm, seed = recipe.arm, recipe.seed
        net = evaluate.load(recipe, folder, recipe.steps)
    meta = frozen.verify(cache)
    data = frozen.read(cache / "ranks.bin", meta["data"], "cpu")
    groups = {}
    indices = sample(meta, 7500)
    if any(i % 4 != 3 for i in indices):
        raise ValueError("expected fourth windows")
    for pos, index in enumerate(indices, 1):
        entry = meta["entries"][index]
        classes = entry[-1]
        x, y, labels = frozen.unpack(data, entry)
        task = net.classification if classes else net.regression
        observed = predict(task, x, y, labels, classes)
        changed = predict(task, x, shuffle(y, index), labels, classes)
        groups.setdefault(kind(classes), []).append(
            dict(**observed, shuffled_error=changed["error"])
        )
        if pos % 8 == 0:
            print(
                f"stage=label_control arm={arm} seed={seed} completed={pos}/{len(indices)}",
                flush=True,
            )
    stats = []
    for name in sorted(groups):
        rows = groups[name]
        result = dict(arm=arm, seed=seed, task=name, tables=len(rows))
        for key in ("error", "shuffled_error", "before_icl", "after_icl", "spread", "channel_sd"):
            reduce = np.mean if key.endswith("error") else np.median
            result[key] = float(reduce([r[key] for r in rows])) if key in rows[0] else None
        stats.append(result)
    evidence.write_csv(out, stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "cache", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--reference", action="store_true")
    measure(**vars(parser.parse_args()))
