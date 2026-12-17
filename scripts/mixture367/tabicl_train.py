"""Synthetic-only training and evaluation of shared or separate TabICLv2 checkpoints."""

import argparse
import hashlib
import io
import json
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import torch

from r0.modules import model
from r0.modules.episodes import CompactPredictorView

from . import mixture_schedule, nominal, tabicl_optimization, tabicl_specialists
from .mixture_validation import balanced_scores
from .mixture_validation import evaluate as evaluate
from .similarity_screen import PINS, episode, inventory
from .tabicl_initialization import initialize
from .tabicl_recompute import activation_context
from .tabicl_recompute import recompute as recompute

ENCODINGS = (
    "rank",
    "support",
    "pairs",
    "symmetric",
    "equivariant",
    "equivariant-pairs",
    "relative",
)


def sample(pool, record, context, queries):
    if "arm" in record:
        pool = pool / record["arm"] / "pool"
    view, targets = episode(pool, record, queries)
    if context == view.context_count:
        return view, targets
    # Draw a prefix, retaining the first representative of each context class.
    # This never inspects the queries to determine the vocabulary or the support.
    observed = set(view.context_targets)
    keep = {view.context_targets.index(k) for k in view.classes if k in observed}
    if context < len(keep):
        raise ValueError("context is smaller than the class vocabulary")
    for i in range(context):
        if len(keep) == context:
            break
        keep.add(i)
    indices = sorted(keep) + list(range(view.context_count, view.row_count))
    return CompactPredictorView(
        view.task_type,
        view.features,
        view.values[indices],
        view.tags[indices],
        view.strings,
        tuple(view.row_ids[i] for i in indices),
        context,
        tuple(view.context_targets[i] for i in indices[:context]),
        view.classes,
        view.class_provenance,
    ), targets


def schedule(pool, spec):
    train, held = inventory(pool, spec["seed"])
    task = spec["task"]
    if task != "shared":

        def eligible(row):
            return (row["task_type"] == "regression") == (task == "regression")

        train, held = list(filter(eligible, train)), list(filter(eligible, held))
    if spec["validation"] > len(held) or not train:
        raise ValueError("insufficient tables")
    return train, held[: spec["validation"]]


def objective(pred, targets, task, *, separate=False):
    loss = model.tabicl_loss(pred, targets)
    # Balance the two losses when a backbone serves both tasks.
    return loss / 999 if task == "shared" and not separate and not pred.classes else loss


def build(spec, device):
    if spec.get("separate_tasks"):
        return tabicl_specialists.build(spec, device, build)
    config = model.TabICLv2Config(
        task=spec["task"],
        profile=spec["profile"],
        encoding=spec.get("encoding", "rank"),
        v2_layout=spec.get("v2_layout", False),
    )
    if config.v2_layout and spec.get("init", "default") != "default":
        raise ValueError("the released layout requires standard initialization")
    net = model.TabICLv2(config, rng=torch.Generator().manual_seed(spec["seed"]))
    initialize(net, spec.get("init", "default"))
    return net.to(device)


def save(path, data):
    temp = path.with_suffix(".tmp")
    torch.save(data, temp)
    temp.replace(path)


def warm_start(net, path):
    previous = model.load_tabicl(path)
    if previous.config != net.config:
        raise ValueError("incompatible previous stage")
    net.load_state_dict(previous.state_dict())
    return model.weight_fingerprint(previous)


def training_order(rows):
    return hashlib.sha256(json.dumps([r["identity"] for r in rows]).encode()).hexdigest()


def extend_checkpoint(parent, manifest, plan):
    """Continue a completed mixed run only on a strict extension of its exact schedule."""
    raw = (parent / "checkpoint.pt").read_bytes()
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    spec = plan["spec"]
    step = state["step"]
    if not 0 < step < spec["steps"] or step != state["plan"]["spec"]["steps"]:
        raise ValueError("extend a completed shorter run")
    prefix = manifest["training"][: step * spec["batch"]]
    original = dict(manifest, training=prefix)
    if "rejected" in manifest:
        original["rejected"] = [r for r in manifest["rejected"] if r["position"] < len(prefix)]
    parent_spec = dict(spec, steps=step)
    # A new stage can affect future updates only. An existing stage must
    # already be bound to the exact same boundary and length in the parent.
    if "context_stage" in spec and spec["context_stage"][0] >= step:
        del parent_spec["context_stage"]
        del original["context_stage"]
    expected = dict(
        plan,
        spec=parent_spec,
        train_order=training_order(prefix),
        schedule_sha256=mixture_schedule.digest(original),
    )
    if state["plan"] != expected or json.loads((parent / "schedule.json").read_bytes()) != original:
        raise ValueError("extension must preserve the original schedule and settings")
    source = dict(
        checkpoint_sha256=hashlib.sha256(raw).hexdigest(),
        schedule_sha256=expected["schedule_sha256"],
        step=step,
        fingerprint=state["fingerprint"],
    )
    state["extensions"] = [*state.get("extensions", []), source]
    state["plan"] = plan
    return state


def run(pool, out, spec, device="cpu", *, resume=False, stop=None, initial=None, extend_from=None):
    precision = spec.get("precision", "fp32")
    if precision not in ("fp32", "bf16"):
        raise ValueError("unsupported training precision")
    maximum = spec.get("gradient_clip", 1.0)
    v2_loss = spec.get("loss_recipe") == "v2"
    if "loss_recipe" in spec and not (
        v2_loss and spec.get("v2_layout") and spec.get("separate_tasks")
    ):
        raise ValueError("v2 losses require separate v2 predictors")
    # Only the archived paper pilot summed the 999 pinball gradients.
    separate = bool(not v2_loss and spec.get("v2_layout") and spec.get("separate_tasks"))
    if not 0 < maximum < float("inf"):
        raise ValueError("expected a positive finite gradient limit")
    if extend_from is not None and "lr_schedule" in spec:
        raise ValueError("a cosine schedule cannot be extended without changing past rates")
    if (
        not 10 <= spec["context"] <= 3072
        or not 1 <= spec["queries"] <= 1024
        or not 0 < spec["lr"] < 1
        or min(spec[k] for k in ("batch", "steps", "validation", "interval")) < 1
    ):
        raise ValueError("invalid training configuration")
    if "observation" in spec and "mixture" not in spec:
        raise ValueError("synthetic observations require a mixture")
    if "validation_mix" in spec and "mixture" not in spec:
        raise ValueError("balanced validation requires a mixture")
    if "context_stage" in spec and "mixture" not in spec:
        raise ValueError("context stages require a mixture")
    if extend_from is not None and (resume or initial is not None or "mixture" not in spec):
        raise ValueError("extend a mixture into a new run without resume or warm start")
    if initial is not None and spec.get("init", "default") != "default":
        raise ValueError("initialization cannot be combined with a warm start")
    net = build(spec, device)
    manifest = None
    if "mixture" in spec:
        if initial is not None:
            raise ValueError("mixture screens require fresh weights to preserve the split")
        manifest = mixture_schedule.manifest(pool, spec)
        train, held = manifest["training"], manifest["validation"]
        if "rejected" in manifest:
            reasons = Counter(r["reason"] for r in manifest["rejected"])
            print(
                f"stage=data context_screen rejected={len(manifest['rejected'])}"
                f" reasons={dict(reasons)}",
                flush=True,
            )
    else:
        train, held = schedule(pool, spec)
    plan = dict(
        spec=spec,
        publication=manifest["publications"]
        if manifest
        else json.loads(PINS.read_bytes())["native"],
        train_order=training_order(train),
        validation=[r["identity"] for r in held],
    )
    schedule_file = out / "schedule.json"
    if manifest:
        plan["schedule_sha256"] = mixture_schedule.digest(manifest)
        if resume and json.loads(schedule_file.read_bytes()) != manifest:
            raise ValueError("changed training schedule")
        print(
            f"stage=data schedule_sha256={plan['schedule_sha256']} tables={len(train)}", flush=True
        )
    if initial is not None:
        plan["initial_fingerprint"] = warm_start(net, initial)
    optimizer = tabicl_optimization.build(net, spec)
    checkpoint = out / "checkpoint.pt"
    log = out / "metrics.jsonl"
    start = 0
    history = []
    extensions = []
    if resume or extend_from is not None:
        if resume:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        else:
            state = extend_checkpoint(extend_from, manifest, plan)
        extensions = state.get("extensions", [])
        if state["plan"] != plan:
            raise ValueError("changed training schedule")
        net.load_state_dict(state["model"])
        if model.weight_fingerprint(net) != state["fingerprint"]:
            raise ValueError("changed model weights")
        optimizer.load_state_dict(state["optimizer"])
        start = state["step"]
        history = state["history"]
        if not 0 <= start <= spec["steps"] or history[-1]["step"] != start:
            raise ValueError("invalid checkpoint step")
    if not resume:
        out.mkdir(parents=True)
        if manifest:
            schedule_file.write_text(json.dumps(manifest, sort_keys=True, separators=(",", ":")))
        if extend_from is not None:
            save(checkpoint, state)
            log.write_text("".join(json.dumps(x, allow_nan=False) + "\n" for x in history))
            print(
                f"stage=extend step={start} parent_sha256={extensions[-1]['checkpoint_sha256']}",
                flush=True,
            )
    print(
        f"stage=setup parameters={sum(p.numel() for p in net.parameters())} step={start}",
        flush=True,
    )

    def read(record, context=spec["context"]):
        return sample(pool, record, context, spec["queries"])

    losses = Counter()
    counts = Counter()

    def breakdown():
        return {key: losses[key] / count for key, count in counts.items()}

    def record(step, train_loss):
        print(f"stage=validation step={step}", flush=True)
        metrics = evaluate(net, (read(row) for row in held))
        event = dict(
            step=step,
            tables=step * spec["batch"],
            query_targets=step * spec["batch"] * spec["queries"],
            training_loss=train_loss,
            training_means=breakdown(),
            training_counts=dict(counts),
            metrics=metrics,
        )
        if isinstance(optimizer, tabicl_optimization.MuonTraining):
            event["learning_rates"] = optimizer.rates(step)
        if "precision" in spec:
            event["training_precision"] = precision
        if manifest and "balanced_validation" in manifest:
            print(f"stage=validation step={step} panel=balanced-v1", flush=True)
            event["balanced_validation"] = balanced_scores(
                net, manifest["balanced_validation"], read
            )
        if "context_stage" in spec and step > spec["context_stage"][0]:
            boundary, length = spec["context_stage"]
            event["training_context"] = length
            event["context_rows"] = spec["batch"] * (
                boundary * spec["context"] + (step - boundary) * length
            )
        print(json.dumps(event), flush=True)
        history.append(event)
        save(
            checkpoint,
            dict(
                plan=plan,
                model=net.state_dict(),
                optimizer=optimizer.state_dict(),
                step=step,
                fingerprint=model.weight_fingerprint(net),
                history=history,
                extensions=extensions,
            ),
        )
        log.write_text("".join(json.dumps(x, allow_nan=False) + "\n" for x in history))

    if start == 0 and not resume:
        record(0, None)
    total = 0.0
    count = 0
    tick = time.monotonic()
    for step in range(start + 1, spec["steps"] + 1):
        context = mixture_schedule.training_context(spec, step)
        if "context_stage" in spec and step == spec["context_stage"][0] + 1:
            print(f"stage=training step={step} context={context}", flush=True)
        net.train()
        if isinstance(optimizer, tabicl_optimization.MuonTraining):
            optimizer.prepare(step)
        optimizer.zero_grad(set_to_none=True)
        for index, predictor, divisor in tabicl_specialists.batches(
            net, train, step, spec["batch"]
        ):
            view, targets = read(train[index], context)
            if "observation" in spec:
                view = nominal.apply(view, index, spec["observation"])
            with activation_context(predictor, spec, len(view.features)):
                with (
                    torch.autocast(torch.device(device).type, dtype=torch.bfloat16)
                    if precision == "bf16"
                    else nullcontext()
                ):
                    pred = predictor(view)
                    loss = (
                        tabicl_specialists.v2_loss(pred, targets)
                        if v2_loss
                        else objective(pred, targets, spec["task"], separate=separate)
                    )
                (loss / divisor).backward()
            value = float(loss.detach())
            if separate and not view.classes:
                # Only the report is per quantile. Backward used their sum.
                value /= 999
            total += value
            if view.classes:
                key = "cross_entropy"
            else:
                key = "pinball_per_quantile"
                if spec["task"] == "regression":
                    value /= 999
            losses[key] += value
            counts[key] += 1
            count += 1
        norm = tabicl_specialists.clip(net, maximum)
        optimizer.step()
        if step == 1 or step % 16 == 0 or step in (stop, spec["steps"]):
            peak = torch.cuda.max_memory_allocated(device) / 2**30 if device == "cuda" else None
            memory = f" peak_gib={peak:.3f}" if peak is not None else " device=cpu"
            by_task = " ".join(f"{key}={value:.6f}" for key, value in breakdown().items())
            print(
                f"stage=training step={step}/{spec['steps']} loss={total / count:.6f} {by_task} "
                f"grad_norm={float(norm):.4f} elapsed={time.monotonic() - tick:.2f}{memory}",
                flush=True,
            )
        if step % spec["interval"] == 0 or step in (stop, spec["steps"]):
            record(step, total / count)
            total = count = 0
            counts.clear()
            losses.clear()
        if step == stop:
            return net
    tabicl_specialists.export(out, spec, net)
    return net


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument(
        "--mixture", help="active arm or weighted blend, --pool points to the S1 root"
    )
    parser.add_argument(
        "--schedule-version",
        choices=(1, 2, 3, 4),
        type=int,
        help="2 uses declared classes, 3 screens copies, 4 also excludes simple recodes.",
    )
    parser.add_argument(
        "--observation",
        choices=nominal.POLICIES,
        help="sample categorical features on synthetic training tables only (schedule 3 or 4)",
    )
    parser.add_argument("--encoding", choices=ENCODINGS)
    parser.add_argument(
        "--separate-tasks",
        action="store_true",
        default=None,
        help="train two independent transformers on a common schedule",
    )
    parser.add_argument("--data-seed", type=int, help="override training order seed for --mixture")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", choices=["cpu", "small", "medium", "paper"], default="cpu")
    parser.add_argument(
        "--task", choices=["shared", "classification", "regression"], default="shared"
    )
    parser.add_argument(
        "--init",
        choices=["default", "zero", "scaled", "aligned", "labels"],
        help="experimental weight initialization for fresh runs, saved in the checkpoint plan",
    )
    parser.add_argument(
        "--checkpoint-activations",
        action="store_true",
        default=None,
        help="recompute column and row stacks in backward to reduce training memory",
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--seed", type=int, default=36701)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--context", type=int, default=96)
    parser.add_argument(
        "--context-stage",
        type=int,
        nargs=2,
        metavar=("AFTER_STEP", "ROWS"),
        help="increase training context after this many updates, leaving validation fixed",
    )
    parser.add_argument("--queries", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--optimizer", choices=["adamw", "muon", "muon-v2"])
    parser.add_argument("--v2-layout", action="store_true", default=None)
    parser.add_argument("--loss-recipe", choices=["v2"])
    parser.add_argument("--lr-schedule", choices=["cosine"])
    parser.add_argument("--gradient-clip", type=float)
    parser.add_argument("--precision", choices=["fp32", "bf16"])
    parser.add_argument("--checkpoint-above", type=int, metavar="FEATURES")
    parser.add_argument("--interval", type=int, default=64)
    parser.add_argument("--validation", type=int, default=128)
    parser.add_argument("--validation-mix", choices=["balanced-v1"])
    parser.add_argument("--initial", type=Path, help="start a new stage from a previous NPZ")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--extend-from",
        type=Path,
        help="continue a finished mixture run to a higher total --steps in a fresh --out",
    )
    args = parser.parse_args()
    if args.data_seed is not None and not args.mixture:
        parser.error("--data-seed requires --mixture")
    if args.schedule_version is not None and not args.mixture:
        parser.error("--schedule-version requires --mixture")
    if args.mixture:
        source = args.out if args.resume else args.extend_from
        if args.schedule_version is None:
            args.schedule_version = (
                2
                if source is None
                else json.loads((source / "schedule.json").read_bytes())["version"]
            )
        if args.schedule_version == 1:
            args.schedule_version = None  # The original checkpoint spec omitted this field.
    torch.set_num_threads(1)
    spec = {
        k: v
        for k, v in vars(args).items()
        if v is not None and k not in {"pool", "out", "device", "resume", "initial", "extend_from"}
    }
    run(
        args.pool,
        args.out,
        spec,
        args.device,
        resume=args.resume,
        initial=args.initial,
        extend_from=args.extend_from,
    )


if __name__ == "__main__":
    main()
