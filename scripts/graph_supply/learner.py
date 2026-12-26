"""BF16 training measurements with the same v2 losses as the frozen specialist run."""

import math
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from . import demand


@dataclass(frozen=True)
class Tensors:
    values: torch.Tensor
    support: torch.Tensor
    labels: torch.Tensor

    @property
    def classification(self):
        return self.support.dtype == torch.int64


def tensors(batch, *, device):
    """Synchronous transfer. Release shared input pages only after this call."""
    data = borrowed(batch)
    return Tensors(*(x.to(device, copy=True) for x in (data.values, data.support, data.labels)))


def borrowed(batch):
    """CPU views for the pinned loader. The caller must keep the input page leased."""
    size, rows, width = batch.values.shape
    if len(batch.records) != size or len({bool(r["classes"]) for r in batch.records}) != 1:
        raise ValueError("one specialist per batch required")
    batch.check(size, rows, width)
    labels = batch.labels
    if not batch.records[0]["classes"]:
        # Match the FP64 normalization in v2_loss before casting to the loss dtype.
        loc = np.array([r["location"] for r in batch.records], np.float64)[:, None]
        scale = np.array([r["scale"] for r in batch.records], np.float64)[:, None]
        if not (np.isfinite(scale) & (scale > 0)).all():
            raise ValueError("invalid regression scale")
        labels = ((labels.astype(np.float64) - loc) / scale).astype(np.float32)
        if not np.isfinite(labels).all():
            raise ValueError("invalid normalized label")
    return Tensors(*(torch.from_numpy(a) for a in (batch.values, batch.support, labels)))


def loss(raw, labels, *, table_values=None):
    if raw.shape[:2] != labels.shape or raw.ndim != 3:
        raise ValueError("one loss target per query required")
    if labels.dtype == torch.int64 and raw.size(-1) == 10:
        if table_values is not None:
            parts = F.cross_entropy(raw.detach().flatten(0, 1), labels.flatten(), reduction="none")
            table_values.append(parts.view_as(labels).mean(1, dtype=torch.float32))
        return F.cross_entropy(raw.flatten(0, 1), labels.flatten())
    if labels.dtype != torch.float32 or raw.size(-1) != 999:
        raise ValueError("wrong v2 prediction head")
    levels = torch.linspace(0, 1, 1001, device=raw.device, dtype=raw.dtype)[1:-1]
    error = labels.unsqueeze(-1) - raw
    terms = torch.maximum(error * levels, error * (levels - 1))
    if table_values is not None:
        table_values.append(terms.detach().mean((1, 2), dtype=torch.float32))
    return terms.mean()


def read_loss(objective, table_values, count):
    """Share the existing scalar readback. Never copy query predictions to the host."""
    if table_values is None:
        return float(objective.detach()), {}
    if len(table_values) != 1 or table_values[0].shape != (count,):
        raise ValueError("incomplete table losses")
    value, *losses = torch.cat((objective.detach().view(1), table_values[0])).tolist()
    if not all(0 <= v < math.inf for v in losses):
        raise ValueError("invalid table loss")
    return value, {"table_loss": losses}


def rates(updates, *, rows, features, elapsed, wait, profile="paper", pooled=False, schedule=None):
    """Total wall includes input wait and updates. Exclude warmup and recomputation."""
    if not updates or not math.isfinite(elapsed) or not elapsed > 0 or not 0 <= wait <= elapsed:
        raise ValueError("incomplete learner interval")
    counts = {True: 0, False: 0}
    for item in updates:
        n, classification = item["count"], item["classification"]
        if type(n) is not int or n < 1 or type(classification) is not bool:
            raise ValueError("invalid measured table count")
        counts[classification] += n
    tables = sum(counts.values())
    flops = 3 * sum(
        n
        * demand.forward_flops(
            rows, features, demand.context_size(rows), cls, profile=profile, pooled=pooled
        )
        for cls, n in counts.items()
    )
    if schedule is not None:
        flops = 3 * sum(
            demand.batch_forward_flops(
                rows,
                features,
                demand.context_size(rows),
                item["classification"],
                item["count"],
                schedule,
                profile=profile,
            )
            for item in updates
        )
    wait_fraction = wait / elapsed
    mfu = flops / elapsed / demand.PEAK
    return dict(
        tables=tables,
        classification=counts[True],
        regression=counts[False],
        tables_per_second=tables / elapsed,
        seconds=elapsed,
        wait_s=wait,
        wait_fraction=wait_fraction,
        flops=flops,
        tflops=flops / elapsed / 1e12,
        mfu=mfu,
        wait_passed=wait_fraction < 0.05,
        meets_30=mfu >= 0.3,
        meets_50=mfu >= 0.5,
    )


class Training:
    """One task's transformer, including the FP32 Muon updates used for #367."""

    def __init__(self, classification, *, device, profile="paper", optimizer="muon"):
        from mixture367.tabicl_optimization import FullMuon

        from r0.modules.model import TabICLv2, TabICLv2Config

        self.clip = 10.0
        self.watch = None
        self.pending = 0
        self.device = torch.device(device)
        self.classification = classification
        config = TabICLv2Config(
            profile=profile,
            task="shared"
            if classification is None
            else ("classification" if classification else "regression"),
            v2_layout=True,
        )
        self.net = TabICLv2(config, rng=torch.Generator().manual_seed(36701)).to(device).train()
        if optimizer == "adamw":
            from .step_training import FusedAdamW

            self.optimizer = FusedAdamW(self.net)
        elif optimizer == "muon":
            self.optimizer = FullMuon(self.net, 0.0008, cosine_steps=10000, fp32=True)
        else:
            raise ValueError("unknown probe optimizer")

    def objective(
        self, batch, *, row_tokens=16384, column_tile=None, schedule=None, table_values=None
    ):
        from mixture367.tabicl_recompute import recompute

        if self.classification is not None and batch.classification != self.classification:
            raise ValueError("incorrect specialist for batch")
        checkpoint = (
            nullcontext()
            if column_tile is None
            else recompute(self.net, columns_per_chunk=column_tile)
        )
        with (
            checkpoint,
            torch.autocast(
                self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
            ),
        ):
            raw = self.net.forward_prepared_tables(
                batch.values, batch.support, row_tokens=row_tokens, schedule=schedule
            )
        return loss(raw, batch.labels, table_values=table_values)

    def update(self, batch, *, step, **options):
        optimizer = self.optimizer
        if self.pending:
            raise ValueError("unfinished gradient window")
        optimizer.prepare(step)
        optimizer.zero_grad(set_to_none=True)
        objective = self.objective(batch, **options)
        objective.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            self.net.parameters(), self.clip, error_if_nonfinite=True
        )
        if not bool(torch.isfinite(objective)):
            raise ValueError("nonfinite training loss")
        flags = (
            {}
            if self.watch is None
            else self.watch.observe(
                batch.classification, loss=float(objective.detach()), norm=float(norm.detach())
            )
        )
        optimizer.step()
        return dict(
            **flags,
            count=len(batch.values),
            classification=batch.classification,
            loss=float(objective.detach()),
            grad_norm=float(norm.detach()),
        )


class Window:
    """One gradient per table, averaged before clipping, including the final short window."""

    def __init__(self, trainer, *, initial, target=128):
        self.trainer = trainer
        self.step = initial
        self.tables = 0
        self.pending = 0
        self.target = target
        self.total_loss = 0.0

    def prepare_step(self, tick, norm):
        """Set the table-clock rate only after the unmodified gradient passes the watch."""
        self.trainer.optimizer.prepare(tick)

    def step_due(self, count, last):
        return last or self.pending + count >= self.target

    def add(self, batch, *, last, table_goal=None, report_tables=False, **options):
        count = len(batch.values)
        due = self.step_due(count, last)
        net = self.trainer.net
        opt = self.trainer.optimizer
        if not self.pending:
            if table_goal is None:
                opt.prepare(self.step + 1)
            opt.zero_grad(set_to_none=True)
        observations = None
        if report_tables:
            observations = []
            options["table_values"] = observations
        objective = self.trainer.objective(batch, **options)
        (objective * count).backward()
        self.pending += count
        self.trainer.pending = self.pending
        value, measured = read_loss(objective, observations, count)
        if not math.isfinite(value):
            raise ValueError("nonfinite training loss")
        self.total_loss += value * count
        flags = {}
        window = self.pending
        norm = None
        if due:
            for p in net.parameters():
                if p.grad is not None:
                    p.grad.div_(window)
            norm = float(
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), self.trainer.clip, error_if_nonfinite=True
                )
            )
            if self.trainer.watch is not None:
                flags = self.trainer.watch.observe(
                    batch.classification, loss=self.total_loss / window, norm=norm
                )
            if table_goal is not None:
                # Ready-first packing changes the number of optimizer calls.
                # Advance the cosine by tables, reaching its endpoint exactly.
                self.prepare_step(max(1, opt.steps * (self.tables + window) / table_goal), norm)
            opt.step()
            self.trainer.pending = 0
            self.total_loss = 0.0
            self.step += 1
            self.tables += window
            self.pending = 0
        return dict(
            count=count,
            classification=batch.classification,
            loss=value,
            **measured,
            grad_norm=norm,
            window=window,
            stepped=norm is not None,
            optimizer_step=self.step,
            **flags,
        )
