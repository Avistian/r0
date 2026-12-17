"""Verify training, weights and paired evaluation inputs for the #367 transformer screens."""

import hashlib
import json
from pathlib import Path

import torch
from context_study import ARMS, read
from mixture367 import mixture_schedule as schedules
from mixture367 import tabicl_queries as queries
from mixture367 import tabicl_train as train
from mixture367.tabicl_reference import recipe
from mixture367.tabicl_transfer import load_run
from panel_study import checked

DOC = Path(__file__).parent
MIXTURE = ",".join(ARMS)


def specification(seed, encoding, steps, mixture=MIXTURE):
    spec = dict(recipe(mixture, seed), steps=steps)
    if encoding != "rank":
        spec["encoding"] = encoding
    return spec


def shared_parameters(spec, original):
    """Check all common parameters by name, including the two prediction heads."""
    initial = train.build(spec, "cpu").state_dict()
    if any(not torch.equal(initial[name], value) for name, value in original.items()):
        raise ValueError("unmatched common initialization")
    return sum(value.numel() for value in original.values())


def optimizer_steps(plan):
    """The two independent predictors can skip a whole batch of the other task."""
    size = plan["batch"]
    training = plan["training"]
    result = dict(classification=0, regression=0)
    for i in range(0, len(training), size):
        labels = {row["task_type"] == "regression" for row in training[i : i + size]}
        result["classification"] += False in labels
        result["regression"] += True in labels
    return result


def audit_run(run, spec, plan, parent=None):
    net, actual, metadata = load_run(run)
    if metadata["spec"] != spec or actual != plan:
        raise ValueError("different experiment or training stream")
    state = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=True)
    order = train.training_order(plan["training"])
    if state["plan"] != dict(
        spec=spec,
        publication=plan["publications"],
        train_order=order,
        validation=[r["identity"] for r in plan["validation"]],
        schedule_sha256=schedules.digest(plan),
    ):
        raise ValueError("training plan mismatch")
    history = (run / "metrics.jsonl").read_bytes()
    events = list(map(json.loads, history.splitlines()))
    steps = spec["steps"]
    if (
        events != state["history"]
        or [e["step"] for e in events] != list(range(0, steps + 1, spec["interval"]))
        or events[-1]["tables"] != 4 * steps
        or events[-1]["query_targets"] != 4 * steps * 32
        or events[-1]["context_rows"] != 4 * (768 * 96 + (steps - 768) * 512)
    ):
        raise ValueError("incorrect training history or exposure")
    states = state["optimizer"]["state"]
    groups = state["optimizer"]["param_groups"]
    if (
        len(groups) != 1
        or groups[0]["lr"] != spec["lr"]
        or set(groups[0]["params"]) != set(states)
        or max(v["step"].item() for v in states.values())
        != (max(optimizer_steps(plan).values()) if spec.get("separate_tasks") else steps)
        or not all(
            0 < v["step"].item() <= steps
            and torch.isfinite(v["exp_avg"]).all()
            and torch.isfinite(v["exp_avg_sq"]).all()
            for v in states.values()
        )
    ):
        raise ValueError("incomplete or nonfinite optimizer state")
    if spec.get("separate_tasks"):
        counts = optimizer_steps(plan)
        for key, (name, value) in zip(groups[0]["params"], net.named_parameters(), strict=True):
            task = name.split(".", 1)[0]
            if (
                states[key]["step"].item() != counts[task]
                or states[key]["exp_avg"].shape != value.shape
            ):
                raise ValueError("optimizer updated a predictor outside its own task")
    if "balanced_validation" in plan:
        for event in events:
            scores = event["balanced_validation"]
            if scores["tables"] != 96 or set(scores["source"]) != set(ARMS):
                raise ValueError("incomplete balanced validation record")
    expected = []
    if parent is not None:
        _, previous, base = load_run(parent)
        prefix = len(previous["training"])
        if (
            previous["training"] != plan["training"][:prefix]
            or not history.startswith((parent / "metrics.jsonl").read_bytes())
            or dict(spec, steps=base["spec"]["steps"]) != base["spec"]
        ):
            raise ValueError("training extension changed the parent")
        expected = [
            *base["extensions"],
            dict(
                step=base["spec"]["steps"],
                fingerprint=base["fingerprint"],
                schedule_sha256=base["schedule_sha256"],
                checkpoint_sha256=hashlib.sha256(
                    (parent / "checkpoint.pt").read_bytes()
                ).hexdigest(),
            ),
        ]
    if metadata["extensions"] != expected:
        raise ValueError("missing or unexpected parent")
    return metadata, sum(p.numel() for p in net.parameters())


def samples(pool, spec):
    plan = schedules.manifest(pool, spec)
    extra = schedules.extra_validation(pool, spec, plan, 384, skip=704)
    rows = (
        plan["training"]
        + plan["validation"]
        + plan["test"]
        + extra
        + plan.get("balanced_validation", [])
    )
    if len({r["source_sha256"] for r in rows}) != len(rows):
        raise ValueError("shared training or held source")
    if any(r["block"] != 94 for r in extra):
        raise ValueError("unexpected held validation block")
    return plan, extra


def verify_reports(paths, metadata, extra, controls):
    dev = read(paths["dev"])
    panel = read(paths["panel"])
    syn = read(paths["synthetic"])
    for value in (dev, syn):
        if any(value[k] != v for k, v in metadata.items()):
            raise ValueError("foreign evaluation")
    if (
        dev["split"] != "development"
        or not dev["diagnostic_only"]
        or dev["panel_sha256"] != controls["panel_sha256"]
        or dev["panel_sha256"] != read(DOC / "context-study.json")["development"]["panel_sha256"]
        or controls["frozen_primary"] is not None
        or len(dev["rows"]) != 48
    ):
        raise ValueError("wrong development panel")
    private = queries.read(paths["private"], metadata, dev["private_sha256"])
    for result, base, raw in zip(dev["rows"], controls["rows"], private, strict=True):
        if (
            any(
                result[k] != base[k] or result[k] != raw[k]
                for k in ("did", "task", "source_sha256", "split_sha256")
            )
            or result["queries"] != len(raw["query_ids"])
            or result["error"] != result["brier" if raw["classes"] else "rmse"]
        ):
            raise ValueError("misaligned private development predictions")
    if (
        syn["split"] != "validation"
        or [syn[k] for k in ("start", "short", "long")] != [768, 96, 512]
        or syn["panel_sha256"] != schedules.digest(extra)
        or syn["panel_sha256"] != read(DOC / "context-study.json")["synthetic"]["panel_sha256"]
        or len(syn["rows"]) != 384
        or any(
            row["identity"] != record["identity"] or row["arm"] != record["arm"]
            for row, record in zip(syn["rows"], extra, strict=True)
        )
    ):
        raise ValueError("synthetic validation drift")
    if panel["panel_sha256"] != read(DOC / "balance.json")["panel_sha256"]:
        raise ValueError("changed synthetic diagnostics")
    return dict(
        panel=checked(panel, metadata["fingerprint"]),
        dev=dev["rows"],
        synthetic=syn["rows"],
    )


def pair_inputs(before, after):
    for part, fields in {
        "panel": ("identity", "task", "family", "draw", "constant"),
        "synthetic": ("identity", "task", "arm", "constant"),
        "dev": ("did", "task", "source_sha256", "split_sha256", "context", "queries"),
    }.items():
        for left, right in zip(before[part], after[part], strict=True):
            if any(left[k] != right[k] for k in fields):
                raise ValueError(f"unpaired {part} measurements")
