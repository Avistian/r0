"""Two independently trained checkpoints. Each table sees only its task's transformer."""

import tempfile
from pathlib import Path

import torch

from r0.modules import model

TASKS = ("classification", "regression")


def add_arguments(parser):
    parser.add_argument(
        "--separate-tasks",
        action="store_true",
        default=None,
        help="train two independent transformers on a common schedule",
    )
    parser.add_argument("--loss-recipe", choices=["v2"])
    parser.add_argument("--target-policy", choices=["binary-v1"])
    parser.add_argument("--support-screen", choices=["exact-v1", "windows-v1"])
    parser.add_argument("--graph-index", help="SHA-256 of the fixed synthetic graph index")
    parser.add_argument("--table-batch-columns", type=int)
    parser.add_argument(
        "--segment-steps",
        type=int,
        help="record the Modal reservation interval, leaving local training uninterrupted",
    )
    parser.add_argument("--v2-layout", action="store_true", default=None)
    parser.add_argument(
        "--snapshot-step",
        type=int,
        help="retain one intermediate mixture predictor for offline evaluation",
    )


def snapshot_step(spec, extend_from):
    step = spec.get("snapshot_step")
    if "snapshot_step" in spec and (
        type(step) is not int
        or not 0 < step < spec["steps"]
        or not spec.get("mixture")
        or extend_from is not None
    ):
        raise ValueError("the snapshot must be an intermediate step of a fresh mixture run")
    return step


def snapshot(run, spec, net, event):
    path = run / f"step-{event['step']}"
    path.mkdir(exist_ok=True)
    export(path, spec, net)
    event["snapshot_fingerprint"] = model.weight_fingerprint(net)


def loss_modes(spec):
    pair = bool(spec.get("v2_layout") and spec.get("separate_tasks"))
    v2 = spec.get("loss_recipe") == "v2"
    if "loss_recipe" in spec and not (v2 and pair):
        raise ValueError("v2 losses require separate v2 predictors")
    # Only the archived paper pilot summed the 999 pinball gradients.
    return v2, pair and not v2


def v2_loss(pred, targets):
    """Train all ten classification outputs, or average over rows and quantile levels."""
    raw = pred.raw
    if len(targets) != len(pred.query_ids):
        raise ValueError("one target per query is required")
    if pred.classes:
        indices = [pred.classes.index(str(v)) for v in targets]
        return torch.nn.functional.cross_entropy(raw, torch.tensor(indices, device=raw.device))
    y = torch.tensor(targets, dtype=torch.float64, device=raw.device)
    y = ((y - pred.target_location) / pred.target_scale).to(raw.dtype)
    levels = torch.linspace(0, 1, raw.size(-1) + 2, device=raw.device, dtype=raw.dtype)[1:-1]
    error = y[:, None] - raw
    return torch.maximum(error * levels, error * (levels - 1)).mean()


class Specialists(torch.nn.Module):
    def __init__(self, classification, regression):
        super().__init__()
        if (classification.config.task, regression.config.task) != TASKS:
            raise ValueError("expected separate classification and regression checkpoints")
        self.classification = classification
        self.regression = regression
        self.config = {task: getattr(self, task).config for task in TASKS}

    def select(self, view):
        return self.classification if view.classes else self.regression

    def forward(self, view):
        return self.select(view)(view)


def build(spec, device, builder):
    if spec["task"] != "shared" or not spec.get("mixture"):
        raise ValueError("separate checkpoints require a shared mixture schedule")
    return Specialists(*(builder(dict(spec, task=t, separate_tasks=False), device) for t in TASKS))


def load(run, spec):
    if spec.get("separate_tasks"):
        return Specialists(*(model.load_tabicl(run / f"{task}.npz") for task in TASKS)).eval()
    return model.load_tabicl(run / "inference.npz").eval()


def export(run, spec, net):
    models = (
        {t: getattr(net, t) for t in TASKS} if isinstance(net, Specialists) else {"inference": net}
    )
    # A timeout while writing a model must not leave a truncated export at its final path.
    with tempfile.TemporaryDirectory(dir=run.parent) as tmp:
        staged = Path(tmp)
        new = []
        for name, predictor in models.items():
            path = run / f"{name}.npz"
            target = staged / path.name
            if path.is_symlink():
                raise ValueError("unexpected inference checkpoint link")
            if path.is_file():
                target.hardlink_to(path)
            else:
                model.save_tabicl(predictor, target)
                new.append(path)
        restored = load(staged, spec)
        if restored.config != net.config or model.weight_fingerprint(
            restored
        ) != model.weight_fingerprint(net):
            raise ValueError("different saved inference checkpoint")
        for path in new:
            path.hardlink_to(staged / path.name)


def batches(net, training, step, size):
    """Keep the original table order and normalize each task's gradient separately."""
    indices = [((step - 1) * size + i) % len(training) for i in range(size)]
    if not isinstance(net, Specialists):
        return [(i, net, size) for i in indices]
    kinds = [training[i]["task_type"] == "regression" for i in indices]
    regressions = sum(kinds)
    return [
        (i, net.regression, regressions) if flag else (i, net.classification, size - regressions)
        for i, flag in zip(indices, kinds, strict=True)
    ]


def clip(net, maximum=1):
    # With set_to_none=True, AdamW skips every absent task, including its
    # momentum, weight decay, and step counter. Clipping is independent too.
    models = (net.classification, net.regression) if isinstance(net, Specialists) else (net,)
    norms = [
        torch.nn.utils.clip_grad_norm_(m.parameters(), maximum, error_if_nonfinite=True)
        for m in models
        if any(p.grad is not None for p in m.parameters())
    ]
    return torch.stack(norms).max()
