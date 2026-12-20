"""Two-minute resident sweep and verified restoration before the live feeder."""

import hashlib
import json
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import torch

from . import a100, stage_checkpoint, step_schedule, step_sweep, step_training


def identity(model):
    """Cover every weight, optimizer tensor, scalar and stability counter."""
    h = hashlib.sha256()

    def feed(item):
        if isinstance(item, torch.Tensor):
            feed(("tensor", str(item.dtype), tuple(item.shape)))
            t = item.detach().contiguous().view(-1).view(torch.uint8)
            h.update(t.cpu().numpy())
        elif isinstance(item, dict):
            h.update(b"{")
            for key in sorted(item):
                feed(key)
                feed(item[key])
            h.update(b"}")
        elif isinstance(item, (tuple, list)):
            h.update(b"[")
            for x in item:
                feed(x)
            h.update(b"]")
        else:
            h.update(json.dumps(item, allow_nan=False).encode() + b"\n")

    feed((model.net.state_dict(), model.optimizer.state_dict(), model.watch.channels))
    return h.hexdigest()


@contextmanager
def restore_after_sweep(models, report):
    """Use ephemeral checkpoints. Restore even the warmup optimizer moments."""
    plan = dict(version="step-0f-warm-v1", stage="A", steps=10000, seed=36701, offset=0)
    with tempfile.TemporaryDirectory() as work:
        records = {}
        for head, engine in models.items():
            root = Path(work) / ("classification" if head else "regression")
            entry = stage_checkpoint.save(root, engine, engine.watch, plan, step=2, cursor=8)
            records[head] = (root, entry, identity(engine))
        yield
        for head, engine in models.items():
            root, entry, before = records[head]
            changed = identity(engine)
            if before == changed:
                raise RuntimeError("sweep did not update specialist")
            engine.optimizer.zero_grad(set_to_none=True)
            step, cursor = stage_checkpoint.resume(root, engine, plan)
            after = identity(engine)
            if before != after or (step, cursor) != (2, 8):
                raise RuntimeError("warmup state changed across checkpoint")
            report.append(
                dict(
                    section="gate-recovery",
                    classification=head,
                    step=step,
                    cursor=cursor,
                    before=before,
                    changed=changed,
                    after=after,
                    sha256=entry["sha256"],
                    saved_bytes=(root / entry["name"]).stat().st_size,
                )
            )
            print(f"stage=recovery head={head} step={step} exact=True", flush=True)


def resident(models, device, report, started):
    """Every timed step updates actual parameters on already-resident inputs."""
    selected = [
        (step_schedule.measured(*shape), i % 2 == 0) for i, shape in enumerate(step_sweep.shapes())
    ]
    tensors = {p: step_sweep._resident(p, h, device) for p, h in selected}
    counters = {True: 2, False: 2}

    def step(i, plan, head):
        model = models[head]
        model.optimizer.zero_grad(set_to_none=True)
        counters[head] += 1
        torch.cuda.reset_peak_memory_stats()
        with step_training.interval(device, device_sync=True) as span:
            stats = model.update(tensors[plan], step=counters[head], **plan.options())
        return dict(**stats, **a100.memory(), **span)

    with restore_after_sweep(models, report), step_training.flash():
        torch.cuda.synchronize()
        report.append(dict(section="cold", seconds=time.monotonic() - started))
        stats = step_sweep.measure(selected, step, report.append, scheduled=True)
        report.append(dict(section="sweep", recorded_spans=True, **stats))
        print(f"stage=sweep seconds={stats['seconds']:.3f} mfu={stats['mfu']:.5f}", flush=True)
