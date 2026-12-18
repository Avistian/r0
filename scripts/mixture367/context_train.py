"""Train query-dependent attention on the pinned Native synthetic publication locally."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from r0.modules import model

from . import training_attempt
from .context_predict import export, restore
from .contextual import ARCHITECTURES, ContextualLearner
from .similarity import SimilarityLearner
from .similarity_screen import (
    BATCH,
    PINS,
    SEEDS,
    TEST,
    TRAIN,
    episode,
    error,
    evaluate,
    inventory,
    summarize,
)


def load(path, device="cpu"):
    data = torch.load(path, map_location="cpu", weights_only=True)
    spec = data["spec"]
    nets = {}
    for name in spec["models"]:
        net = ContextualLearner(name, spec["seed"], spec["width"])
        net.load_state_dict(data["weights"][name], strict=True)
        if model.weight_fingerprint(net) != data["fingerprints"][name]:
            raise ValueError("changed model weights")
        nets[name] = net.to(device).eval()
    return data, nets


def train(pool, out, rows, spec, device, resume=False, stop=None, initial=None):
    expected = configuration(
        rows,
        spec["seed"],
        spec["models"],
        spec["width"],
        spec["lr"],
        spec["queries"],
        spec["epochs"],
    )
    if spec != expected:
        raise ValueError("changed training schedule")
    if not resume:
        out.mkdir(parents=True)
    if initial is not None and not resume:
        (out / "initial.json").write_text(json.dumps(initial, allow_nan=False))
    path = out / "checkpoint.pt"
    if resume:
        training_attempt.recover(out)
        state, nets = load(path, device)
        if state["spec"] != spec:
            raise ValueError("checkpoint configuration mismatch")
    else:
        nets = {
            k: ContextualLearner(k, spec["seed"], spec["width"]).to(device) for k in spec["models"]
        }
        state = dict(spec=spec, step=0)
    opts = {k: torch.optim.AdamW(net.parameters(), lr=spec["lr"]) for k, net in nets.items()}
    for k, opt in opts.items():
        nets[k].train()
        if resume:
            opt.load_state_dict(state["optimizers"][k])
    steps = len(rows) * spec["epochs"] // BATCH
    start = state["step"]
    if len(rows) % BATCH or not 0 <= start <= steps:
        raise ValueError("invalid training schedule")
    training_attempt.begin(out, start, resume=resume)
    total = {k: 0.0 for k in nets}
    tick = time.monotonic()
    count = 0
    for step in range(start, steps):
        for i in range(step * BATCH, (step + 1) * BATCH):
            view, targets = episode(pool, rows[i % len(rows)], spec["queries"])
            for name, net in nets.items():
                loss = error(net(view), targets)
                total[name] += float(loss.detach())
                (loss / BATCH).backward()
            count += 1
        for name, opt in opts.items():
            torch.nn.utils.clip_grad_norm_(nets[name].parameters(), 1, error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
        done = step + 1
        if done == 1 or done % 32 == 0 or done in (stop, steps):
            log = dict(
                step=done,
                steps=steps,
                seed=spec["seed"],
                seconds=round(time.monotonic() - tick, 3),
                mean_training_loss={k: v / count for k, v in total.items()},
            )
            if device.startswith("cuda"):
                log["peak_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
            print(json.dumps(log), flush=True)
            total = {k: 0.0 for k in nets}
            count = 0
            tick = time.monotonic()
            training_attempt.save(
                path,
                dict(
                    spec=spec,
                    step=done,
                    weights={k: v.state_dict() for k, v in nets.items()},
                    fingerprints={k: model.weight_fingerprint(v) for k, v in nets.items()},
                    optimizers={k: v.state_dict() for k, v in opts.items()},
                ),
            )
        if done == stop:
            break
    return nets


def configuration(rows, seed, names, width, lr, queries, epochs):
    if (
        not rows
        or len(rows) % BATCH
        or len({r["identity"] for r in rows}) != len(rows)
        or any(r["block"] > 95 for r in rows)
        or not 1 <= queries <= 1024
        or epochs < 1
        or not 4 <= width <= 1024
        or not 0 < lr < 1
        or not names
        or len(set(names)) != len(names)
    ):
        raise ValueError("invalid training configuration")
    return dict(
        version=1,
        seed=seed,
        models=list(names),
        width=width,
        lr=lr,
        queries=queries,
        epochs=epochs,
        batch=BATCH,
        tables=len(rows),
        publication=json.loads(PINS.read_bytes())["native"],
        schedule_sha256=hashlib.sha256(
            json.dumps([r["identity"] for r in rows]).encode()
        ).hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--models", nargs="+", choices=ARCHITECTURES, default=["joint"])
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--queries", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--tables", type=int, default=TRAIN)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows, held = inventory(args.pool, args.seed)
    test = held[:TEST]
    if not 0 < args.tables <= len(rows):
        parser.error("invalid table count")
    rows = rows[: args.tables]
    spec = configuration(
        rows, args.seed, args.models, args.width, args.lr, args.queries, args.epochs
    )
    baseline = SimilarityLearner("kernel", args.seed).to(args.device)
    initial_report = None
    if not args.resume:
        if args.out.exists():
            parser.error("use a fresh directory or resume an existing checkpoint")
        print("stage=validation step=0", flush=True)
        initial = {
            k: ContextualLearner(k, args.seed, args.width).to(args.device) for k in args.models
        }
        before = evaluate(args.pool, test, dict(kernel=baseline, **initial))
        metrics = {k: summarize(before, k) for k in initial}
        print(metrics, flush=True)
        initial_report = dict(spec=spec, rows=before, summary=metrics)
    nets = train(args.pool, args.out, rows, spec, args.device, args.resume, initial=initial_report)
    print("stage=validation final", flush=True)
    results = evaluate(args.pool, test, dict(kernel=baseline, **nets))
    metrics = {k: summarize(results, k) for k in nets}
    report = dict(
        spec=spec,
        fingerprints={k: model.weight_fingerprint(v) for k, v in nets.items()},
        summary=metrics,
        rows=results,
        launch_authorized=False,
    )
    (args.out / "screen.json").write_text(json.dumps(report, allow_nan=False))
    print(metrics, flush=True)
    for name, net in nets.items():
        path = args.out / f"{name}.npz"
        if not path.exists():
            export(net, path)
        if model.weight_fingerprint(restore(path)) != report["fingerprints"][name]:
            raise ValueError("different exported model")


if __name__ == "__main__":
    main()
