"""One synthetic update, an exact cursor over the frozen stream, and resumable state."""

import os
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict, dataclass

import torch
from graph_supply import learner, step_training
from mixture367 import tabicl_specialists as tasks

from r0.modules import model

from . import frozen

RETAINED = ("tabicl", "axial", "latent-row")
ARMS = (*RETAINED, "induced-icl")
PROFILES = ("small", "paper", "medium")
HORIZONS = (2500, 5000, 7500, 10000)
LONG_STEPS = (7500, 10000)
PEAK_LR = 0.0008
CLIP = 10.0
METHODS = ("original", "muon", "scaled")
RETRY_STEPS = 5000


def arms(profile):
    return RETAINED if profile == "medium" else ARMS


@dataclass(frozen=True)
class Recipe:
    arm: str
    seed: int
    profile: str
    steps: int
    method: str = "original"

    def __post_init__(self):
        if (
            self.arm not in arms(self.profile)
            or self.seed not in frozen.SCHEDULES
            or self.profile not in (*PROFILES, "cpu")
            or self.method not in METHODS
            or type(self.steps) is not int
            or self.steps < 2
            or (self.profile != "cpu" and self.steps not in HORIZONS)
        ):
            raise ValueError("invalid paired training recipe")
        if self.profile == "medium":
            if self.method != "muon" or self.steps not in LONG_STEPS:
                raise ValueError("expected the longer Muon recipe")
        elif (
            self.method != "original"
            and self.profile != "cpu"
            and (self.profile != "small" or self.steps != RETRY_STEPS)
        ):
            raise ValueError("invalid paired training recipe")

    @classmethod
    def decode(cls, record):
        recipe = cls(
            record["arm"],
            record["seed"],
            record["profile"],
            record["steps"],
            record.get("method", "original"),
        )
        if recipe.record() != record:
            raise ValueError("changed recipe")
        return recipe

    def record(self):
        spec = asdict(self)
        version = "r0-35-v3" if self.profile == "medium" else "r0-35-v2"
        if self.method == "original":
            del spec["method"]
            version = "r0-35-v1"
        return dict(
            **spec,
            version=version,
            schedule=frozen.SCHEDULES[self.seed],
            cache=frozen.MANIFEST,
            optimizer="muon-v2-fp32" if self.method == "muon" else "fused-adamw-cosine",
            lr=PEAK_LR,
            clip=CLIP,
            batch=frozen.BATCH,
        )


def networks(recipe):
    def specialist(task):
        config = model.TabICLv2Config(task, recipe.profile, v2_layout=True, trunk=recipe.arm)
        net = model.TabICLv2(config, rng=torch.Generator().manual_seed(recipe.seed))
        if recipe.method == "scaled":
            from mixture367.tabicl_initialization import initialize

            initialize(net, "scaled")
        net.use_fp32_query_scaling()
        return net

    return tasks.Specialists(*(specialist(task) for task in tasks.TASKS))


def schedule(rows):
    # Training examples retain their original widths, with no padding or truncation.
    return model.TableSchedule(
        64 if rows > 1024 else 256,
        512 if rows > 1024 else 1024,
        recompute=rows > 1024,
        packed=True,
        pooled=True,
        compact_queries=True,
    )


class Run:
    def __init__(self, recipe, device):
        self.recipe = recipe
        self.device = torch.device(device)
        self.step = 0
        self.net = networks(recipe).to(self.device)
        if recipe.method == "muon":
            from mixture367.tabicl_optimization import FullMuon

            self.optim = FullMuon(self.net, PEAK_LR, cosine_steps=recipe.steps, fp32=True)
        else:
            self.optim = step_training.FusedAdamW(self.net, steps=recipe.steps, peak=PEAK_LR)
        self.counts = dict.fromkeys(tasks.TASKS, 0)
        if any(p.dtype != torch.float32 for p in self.net.parameters()):
            raise ValueError("expected FP32 parameters")

    def compile(self):
        return sum(step_training.compile_rows(getattr(self.net, t)) for t in tasks.TASKS)

    def predict(self, features, support):
        task = self.net.classification if support.dtype == torch.int64 else self.net.regression
        with (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if self.device.type == "cuda"
            else nullcontext()
        ):
            return task.forward_prepared_tables(
                features, support, schedule=schedule(features.size(1))
            )

    def update(self, batch):
        """One optimizer clock. Average and clip each task separately, skipping absent tasks."""
        if not batch or self.step >= self.recipe.steps:
            raise ValueError("unexpected update or empty batch")
        counts = Counter(y.dtype == torch.int64 for _, y, _ in batch)
        self.optim.prepare(self.step + 1)
        self.optim.zero_grad(set_to_none=True)
        parts = []
        for x, support, labels in batch:
            logits = self.predict(x, support)
            loss = learner.loss(logits, labels)
            (loss / counts[support.dtype == torch.int64]).backward()
            parts.append(loss.detach())
        norm = tasks.clip(self.net, CLIP)
        checked = torch.stack([norm, *parts])
        if not checked.isfinite().all():
            raise ValueError("nonfinite training losses or gradients")
        if self.recipe.method == "muon":
            with torch.profiler.record_function("r0::muon-v2-fp32"):
                self.optim.step()
            lr = self.optim.groups["muon"].param_groups[0]["lr"]
        else:
            self.optim.step()
            lr = self.optim.param_groups[0]["lr"]
        self.step += 1
        report = dict(step=self.step, grad_norm=float(norm), lr=lr)
        for task, key in zip(tasks.TASKS, ("cross_entropy", "pinball"), strict=True):
            group = task == "classification"
            if counts[group]:
                self.counts[task] += 1
                report[key] = (
                    sum(
                        v
                        for v, (_, y, _) in zip(checked[1:].tolist(), batch, strict=True)
                        if (y.dtype == torch.int64) == group
                    )
                    / counts[group]
                )
        return report

    def save(self, path):
        payload = dict(
            recipe=self.recipe.record(),
            step=self.step,
            counts=self.counts,
            weights=self.net.state_dict(),
            optimizer=self.optim.state_dict(),
            rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state() if self.device.type == "cuda" else None,
        )
        tmp = path.with_suffix(".tmp")
        with tmp.open("xb") as file:
            torch.save(payload, file)
            file.flush()
            os.fsync(file.fileno())
        tmp.replace(path)

    def resume(self, path, step):
        state = torch.load(path, weights_only=True, map_location="cpu")
        if (
            self.step
            or not 1 <= step <= self.recipe.steps
            or step != state["step"]
            or state["recipe"] != self.recipe.record()
            or (state["cuda_rng"] is None) != (self.device.type == "cpu")
        ):
            raise ValueError("wrong resume cursor, configuration or stream")
        self.net.load_state_dict(state["weights"], strict=True)
        self.optim.load_state_dict(state["optimizer"])
        self.counts = state["counts"]
        self.step = step
        torch.set_rng_state(state["rng"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
