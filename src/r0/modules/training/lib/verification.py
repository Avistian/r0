"""Predeclared CPU smoke and human-started Colab acceptance packets."""

from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Literal

import torch

from r0.modules.episodes import Episode
from r0.modules.training.lib.budget import Budget
from r0.modules.training.lib.checkpoints import digest, write_json
from r0.modules.training.lib.contracts import VerificationProfile, verification_config
from r0.modules.training.lib.diagnostics import (
    evaluate_episodes,
    learning_acceptance,
    learning_curve_point,
    summarize,
)
from r0.modules.training.lib.execution import prepare_device
from r0.modules.training.lib.recovery import failure_demonstrations, recovery_pair
from r0.modules.training.lib.report import write_report
from r0.modules.training.lib.sampling import KINDS, controlled_episode
from r0.modules.training.lib.trainer import Trainer

SEEDS = (3201, 3202, 3203)
HELDOUT_SEED = 320032


def _advance(
    trainer: Trainer, count: int, after_step: Callable[[Trainer], None] | None = None
) -> None:
    import time

    last = time.monotonic()
    trainer.checkpoint()
    last_step = trainer.steps
    for _ in range(count):
        if trainer.budget.stopping():
            trainer.checkpoint()
            raise ValueError("budget orderly stop before deadline")
        trainer.step()
        if (
            trainer.steps % trainer.config.checkpoint_steps == 0
            or time.monotonic() - last >= trainer.config.checkpoint_seconds
        ):
            trainer.checkpoint()
            last = time.monotonic()
            last_step = trainer.steps
        if after_step is not None:
            after_step(trainer)
    if trainer.steps != last_step:
        trainer.checkpoint()


def run_learning_stage(
    trainer: Trainer, heldout: Sequence[Episode], *, measure_every: int | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one fresh bounded stage; only final weights supply its returned scores."""
    if trainer.steps or (trainer.out / "initial.json").exists():
        raise ValueError("learning stage requires a fresh trainer and output")
    if not heldout:
        raise ValueError("learning stage requires held-out episodes")
    if measure_every is not None and (type(measure_every) is not int or measure_every <= 0):
        raise ValueError("measurement interval must be a positive integer")
    latest: list[dict[str, Any]] | None = None

    def save_point(rows: list[dict[str, Any]]) -> None:
        point = {
            "step": trainer.steps,
            "learning_rate": float(trainer.optimizer.param_groups[0]["lr"]),
            **learning_curve_point(rows),
        }
        directory = trainer.out / "curve"
        directory.mkdir(exist_ok=True)
        write_json(directory / f"step-{trainer.steps:08d}.json", point)
        trainer.journal.event("validation", **point)
        trainer.journal.send({"validation": point["metrics"]}, step=trainer.steps)

    def observe(current: Trainer) -> None:
        nonlocal latest
        assert measure_every is not None
        if current.steps % measure_every == 0 or current.steps == current.config.max_steps:
            latest = evaluate_episodes(current.model, heldout)
            save_point(latest)

    status = "FAIL"
    trainer.budget.start()
    try:
        before = evaluate_episodes(trainer.model, heldout)
        write_json(trainer.out / "initial.json", before)
        if measure_every is not None:
            save_point(before)
        _advance(trainer, trainer.config.max_steps, observe if measure_every is not None else None)
        after = latest if latest is not None else evaluate_episodes(trainer.model, heldout)
        write_json(trainer.out / "final.json", after)
        trainer.journal.send({"validation": summarize(after)}, step=trainer.steps)
        trainer.budget.check()
        status = "PASS"
        return summarize(before), summarize(after)
    except (ValueError, RuntimeError, OSError) as error:
        if "budget" in str(error):
            status = "INCOMPLETE"
        raise
    finally:
        try:
            trainer.finish(status)
        finally:
            trainer.budget.pause()


def verify_training(
    out: Path,
    *,
    profile: VerificationProfile = "cpu",
    tracking: Literal["disabled", "offline", "online"] = "offline",
    project: str = "r0",
    entity: str | None = None,
) -> dict[str, Any]:
    if (out / "manifest.json").exists():
        raise ValueError("verification packet already exists; preserve it rather than rerunning")
    config = verification_config(profile, tracking=tracking, project=project, entity=entity)
    colab = config.device == "cuda"
    protocol = "v2-linear-cooldown" if profile.endswith("-v2") else "v1-constant"
    prepare_device(config)
    budget = Budget(
        out / "budget.json",
        max_steps=config.max_steps,
        max_seconds=config.max_wall_seconds,
        memory_gib=config.max_memory_gib,
    )
    budget.start()
    seeds = SEEDS if colab else SEEDS[:1]
    manifest = {
        "version": 1,
        "profile": profile,
        "protocol": protocol,
        "seeds": seeds,
        "heldout_seed": HELDOUT_SEED,
        "heldout_count_per_kind": 256 if colab else 0,
        "config": asdict(config),
        "thresholds": {
            "overfit_loss_reduction": 0.9,
            "classification_accuracy": 1.0,
            "heldout_median_improvement": 0.05,
            "shuffle_improvement_each_seed": 0.1,
        },
        "recovery_tolerance": {"rtol": 1e-5, "atol": 1e-6},
    }
    write_json(out / "manifest.json", manifest)
    result: dict[str, Any] = {
        "status": "INCOMPLETE",
        "profile": profile,
        "protocol": protocol,
        "overfit": [],
        "learning_acceptance": "NOT_RUN",
        "hosted_walkthrough": "NOT_RUN",
        "manifest_sha256": digest(out / "manifest.json"),
        "learning_curve_steps": list(range(0, 801, 100))
        if colab and protocol == "v2-linear-cooldown"
        else [],
    }
    try:
        for seed in seeds:
            local = replace(config, seed=seed, max_steps=100, overfit=True)
            trainer = Trainer(local, out / f"overfit-{seed}", budget=budget)
            batch = tuple(controlled_episode(seed, 0, kind, overfit=True) for kind in KINDS)
            before = evaluate_episodes(trainer.model, batch)
            _advance(trainer, 100)
            after = evaluate_episodes(trainer.model, batch)
            passed = all(
                a["training_loss"] <= 0.1 * b["training_loss"] and a.get("accuracy", 1) == 1
                for b, a in zip(before, after, strict=True)
            )
            record = {
                "status": "PASS" if passed else "FAIL",
                "seed": seed,
                "steps": trainer.steps,
                "before": before,
                "after": after,
            }
            write_json(trainer.out / "overfit.json", record)
            result["overfit"].append(
                {
                    "status": record["status"],
                    "seed": seed,
                    "steps": trainer.steps,
                    "evidence": str(trainer.out / "overfit.json"),
                }
            )
            trainer.finish()
        result["recovery"] = recovery_pair(
            out / "recovery", config, budget, length=100 if colab else 50, split=40 if colab else 20
        )
        result["failures"] = failure_demonstrations(out / "failures", config, budget)
        if colab:
            heldout = tuple(
                controlled_episode(HELDOUT_SEED, i, kind) for i in range(256) for kind in KINDS
            )
            write_json(out / "heldout.json", [asdict(e) for e in heldout])
            pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
            for seed in seeds:
                trainer = Trainer(
                    replace(config, seed=seed, max_steps=800),
                    out / f"learning-{seed}",
                    budget=budget,
                )
                pairs.append(
                    run_learning_stage(
                        trainer,
                        heldout,
                        measure_every=100 if protocol == "v2-linear-cooldown" else None,
                    )
                )
            result["learning_acceptance"] = learning_acceptance(pairs)
        passed = (
            all(row["status"] == "PASS" for row in result["overfit"])
            and result["recovery"]["status"] == "PASS"
            and result["failures"]["status"] == "PASS"
        )
        if colab:
            passed &= result["learning_acceptance"]["status"] == "PASS"
        result["status"] = "PASS" if passed else "FAIL"
        budget.check()
    except (ValueError, RuntimeError, OSError) as error:
        result.update(status="INCOMPLETE" if "budget" in str(error) else "FAIL", reason=str(error))
    finally:
        budget.pause()
    result["gpu_peak_bytes"] = torch.cuda.max_memory_allocated() if colab else None
    result["budget"] = budget.read()
    write_report(out, result)
    return result
