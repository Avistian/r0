"""Interleaved A100 controls for less redundant work in the existing model."""

import gc
import time
from dataclasses import asdict, dataclass, replace

import torch

from . import a100, demand, learner, regional, step_schedule, step_sweep, step_training


@dataclass(frozen=True)
class Trial:
    plan: step_schedule.Plan
    classification: bool
    first: bool

    def schedule(self, compact):
        base = self.plan.options()["schedule"]
        return replace(base, checkpoint_first=self.first, compact_queries=compact)

    def work(self, compact):
        p = self.plan
        return 3 * demand.batch_forward_flops(
            p.rows,
            p.width,
            demand.context_size(p.rows),
            self.classification,
            p.batch,
            self.schedule(compact),
        )


def cases():
    # Keep both memory anchors and true variable-size examples. Compare full
    # batches and a single selective checkpoint with no target-shape padding.
    for n, f, larger in (
        (4096, 512, False),
        (4096, 512, True),
        (4096, 256, False),
        (4096, 256, True),
        (1024, 64, False),
        (384, 16, False),
        (256, 8, False),
        (25000, 13, False),
        (60000, 4, False),
        (25000, 512, False),
        (60000, 512, False),
    ):
        p = step_schedule.select(n, f)
        if larger:
            p = replace(p, batch=p.batch + 1, row_tile=(p.batch + 1) * n)
        for head in (True, False):
            yield Trial(p.balanced(), head, larger)


def order(index):
    sequence = (False, True, True, False)
    return sequence if index % 2 == 0 else tuple(not compact for compact in sequence)


def _compare(trial, index, model, batch, emit):
    model.optimizer.zero_grad(set_to_none=True)
    # Compare predictions and all gradients before the optimizer can move.
    # This also warms both paths with exactly the dimensions being compared.
    first, second = (regional._observe(model, batch, trial.schedule(t)) for t in (False, True))
    fields = regional._check(first, second)
    del first, second
    emit(dict(section="query-pair", index=index, **fields))


def _measure(trial, index, model, batch, step, emit):
    p = trial.plan
    for pos, compact in enumerate(order(index)):
        model.optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        result = model.update(batch, step=step + pos, schedule=trial.schedule(compact))
        torch.cuda.synchronize()
        seconds = time.monotonic() - start
        flops = trial.work(compact)
        emit(
            dict(
                section="query-update",
                index=index,
                position=pos,
                step=step + pos,
                compact=compact,
                seconds=seconds,
                flops=flops,
                **result,
                **a100.memory(),
            )
        )
        print(
            f"stage=training trial={index} rows={p.rows} width={p.width} batch={p.batch} "
            f"classification={trial.classification} compact={compact} loss={result['loss']:.5f} "
            f"mfu={flops / (seconds * demand.PEAK):.5f} seconds={seconds:.4f} "
            f"peak_gib={a100.memory()['peak_gib']:.2f}",
            flush=True,
        )


def run(device, emit):
    models = {}
    counters = {True: 3, False: 3}
    warm = replace(step_schedule.select(313, 36), batch=4)
    for head in (True, False):
        net = learner.Training(head, device=device, optimizer="adamw")
        models[head] = net
        sample = step_sweep._resident(warm, head, device)
        step_training.proof(net, sample, warm.options(), emit)
        del sample

    with step_training.flash():
        for index, trial in enumerate(cases()):
            p, head = trial.plan, trial.classification
            model = models[head]
            emit(dict(section="query-case", index=index, **asdict(trial)))
            batch = step_sweep._resident(p, head, device)
            try:
                _compare(trial, index, model, batch, emit)
            except torch.cuda.OutOfMemoryError as exc:
                emit(dict(section="query-oom", index=index, reason=str(exc)[:480], **a100.memory()))
                print(f"stage=training trial={index} status=oom", flush=True)
                # Observe uses autograd.grad and has not advanced the optimizer.
            else:
                # A partially applied optimizer update cannot be resumed as a valid control.
                _measure(trial, index, model, batch, counters[head], emit)
                counters[head] += 4
            del batch
            model.optimizer.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
