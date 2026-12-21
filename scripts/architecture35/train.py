"""One synthetic update, an exact cursor over the frozen stream, and resumable state."""

import os
import shutil
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict, dataclass

import torch
from graph_supply import fixed_probe, learner, step_training
from mixture367 import tabicl_specialists as tasks

from r0.modules import model

from . import continuation, frozen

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
    extend: bool = False

    def __post_init__(self):
        if (
            self.arm not in arms(self.profile)
            or self.seed not in frozen.SCHEDULES
            or self.profile not in (*PROFILES, "cpu")
            or self.method not in METHODS
            or type(self.steps) is not int
            or type(self.extend) is not bool
            or self.steps < 2
            or (self.profile != "cpu" and self.steps not in HORIZONS)
        ):
            raise ValueError("invalid paired training recipe")
        if self.extend:
            if (self.profile, self.method, self.steps) != ("medium", "muon", continuation.STEPS):
                raise ValueError("invalid continuation recipe")
        elif self.profile == "medium":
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
            record.get("extend", False),
        )
        if recipe.record() != record:
            raise ValueError("changed recipe")
        return recipe

    @classmethod
    def qualified(cls, arm, seed, survey):
        return cls(
            arm,
            seed,
            survey["profile"],
            survey["steps"],
            survey["method"],
            extend=survey.get("extend", False),
        )

    @property
    def peak(self):
        return continuation.PEAK_LR if self.extend else PEAK_LR

    def record(self):
        spec = asdict(self)
        version = "r0-35-v3" if self.profile == "medium" else "r0-35-v2"
        stream = continuation if self.extend else frozen
        if self.extend:
            version = "r0-35-v4"
            spec["parent"] = continuation.PARENTS[self.arm, self.seed][0]
            spec["probe"] = fixed_probe.SEAL
        else:
            del spec["extend"]
        if self.method == "original":
            del spec["method"]
            version = "r0-35-v1"
        return dict(
            **spec,
            version=version,
            schedule=stream.SCHEDULES[self.seed],
            cache=stream.MANIFEST,
            optimizer="muon-v2-fp32" if self.method == "muon" else "fused-adamw-cosine",
            lr=self.peak,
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


def validate_probes(recipe, rows, end):
    if not recipe.extend or [r["step"] for r in rows] != list(range(0, end + 1, fixed_probe.EVERY)):
        raise ValueError("incomplete synthetic probe sequence")
    reference = fixed_probe.verify(rows[0])
    for r in rows:
        if (
            r["stage"] != "probe"
            or r["arm"] != recipe.arm
            or r["seed"] != recipe.seed
            or r["scores"] != fixed_probe.verify(r)
            or r["alerts"] != fixed_probe.alarms(r, reference)
            or (
                r["step"]
                and all(b["spread"] < 0.001 for b in r["buckets"] if b["task"] == "regression")
            )
        ):
            raise ValueError("unmatched or collapsed synthetic probe")


def rotate(tmp, path):
    """Leave the current recovery intact until the new one can replace it."""
    previous = path.with_name("previous.pt")
    if path.exists():
        for source, target in ((previous, path.with_name("older.pt")), (path, previous)):
            if source.exists():
                pending = target.with_suffix(".tmp")
                shutil.copyfile(source, pending)
                pending.replace(target)
    tmp.replace(path)


class Run:
    def __init__(self, recipe, device):
        self.recipe = recipe
        self.device = torch.device(device)
        self.step = 0
        self.probes = []
        self.net = networks(recipe).to(self.device)
        if recipe.method == "muon":
            from mixture367.tabicl_optimization import FullMuon

            self.optim = FullMuon(self.net, recipe.peak, cosine_steps=recipe.steps, fp32=True)
        else:
            self.optim = step_training.FusedAdamW(self.net, steps=recipe.steps, peak=PEAK_LR)
        self.counts = dict.fromkeys(tasks.TASKS, 0)
        if any(p.dtype != torch.float32 for p in self.net.parameters()):
            raise ValueError("expected FP32 parameters")

    def start_from(self, path):
        """One new schedule after the parent's cosine floor. Only the weights cross phases."""
        recipe = self.recipe
        if not recipe.extend or self.step:
            raise ValueError("parent weights require an unopened continuation")
        digest, expected = continuation.PARENTS[recipe.arm, recipe.seed]
        if frozen.sha(path) != digest:
            raise ValueError("unapproved parent checkpoint")
        parent = Recipe(recipe.arm, recipe.seed, "medium", continuation.PARENT_STEPS, "muon")
        state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        if state["step"] != parent.steps or state["recipe"] != parent.record():
            raise ValueError("different parent recipe or cursor")
        self.net.load_state_dict(state["weights"], strict=True)
        if model.weight_fingerprint(self.net) != expected:
            raise ValueError("parent weights differ from the measured checkpoint")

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
        if self.recipe.extend:
            validate_probes(self.recipe, self.probes, self.step)
            payload["probes"] = self.probes
        with tmp.open("xb") as file:
            torch.save(payload, file)
            file.flush()
            os.fsync(file.fileno())
        if self.recipe.extend:
            rotate(tmp, path)
        else:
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
        if self.recipe.extend:
            self.probes = state["probes"]
            validate_probes(self.recipe, self.probes, step)
        self.net.load_state_dict(state["weights"], strict=True)
        self.optim.load_state_dict(state["optimizer"])
        self.counts = state["counts"]
        self.step = step
        torch.set_rng_state(state["rng"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
