"""Timing and work accounting for the four-arm pilot."""

import contextlib
import json
import sys
import threading
import time


def emit(line):
    """Logging must not turn a verified run into a retry."""
    with contextlib.suppress(OSError):
        print(line, file=sys.stderr, flush=True)


def memory_fields(limit):
    import torch

    from r0.modules import training

    try:
        rss = f"{training.memory_bytes() / 2**30:.3f}"
    except (OSError, ValueError):
        rss = "unknown"

    return (
        f"allocated_gib={torch.cuda.memory_allocated() / 2**30:.3f} "
        f"reserved_gib={torch.cuda.memory_reserved() / 2**30:.3f} "
        f"peak_gib={torch.cuda.max_memory_allocated() / 2**30:.3f} "
        f"host_rss_gib={rss} host_limit_gib={limit:g}"
    )


class LiveUpdates:
    """Report the first result immediately and show memory during long CUDA updates."""

    def __init__(self, config, interval=15):
        self.config = config
        self.interval = interval
        self.cuda = config.device == "cuda"
        self.stop = threading.Event()
        self.thread = None
        self.pending = None
        self.last_report = time.monotonic()

    def heartbeat(self):
        while not self.stop.wait(self.interval):
            pending = self.pending
            if pending is None:
                continue
            step, started = pending
            now = time.monotonic()
            if now - self.last_report >= self.interval:
                emit(
                    f"stage=training heartbeat update={step}/{self.config.max_steps} "
                    f"update_seconds={now - started:.1f} loss=pending "
                    f"{memory_fields(self.config.max_memory_gib)}"
                )

    def update(self, trainer, step):
        started = time.monotonic()
        first = self.cuda and self.thread is None
        self.pending = (step, started)
        if first:
            emit(
                f"stage=training update={step}/{self.config.max_steps} loss=pending "
                f"{memory_fields(self.config.max_memory_gib)}"
            )
            self.thread = threading.Thread(target=self.heartbeat, daemon=True)
            self.thread.start()
        boundary = step % self.config.log_every == 0 or step == self.config.max_steps
        immediate = first or started - self.last_report >= self.interval
        try:
            if self.cuda and not immediate:
                trainer.advance()
            else:
                record = trainer.step()
            if step == 1 and self.cuda:
                import torch

                torch.cuda.synchronize()
        finally:
            self.pending = None
        elapsed = time.monotonic() - started
        if step == 1:
            emit(f"stage=training first_update seconds={elapsed:.6f}")
        if self.cuda and (immediate or boundary):
            line = f"stage=training step={step}/{self.config.max_steps}"
            if immediate:
                line += (
                    f" loss={record.overall_loss:.6g} grad={record.gradient_norm:.4g}"
                    f" lr={record.learning_rate:.4g} tasks={record.tasks}"
                    f" tables/s={len(record.task_ids) / max(elapsed, 1e-9):.2f}"
                    f" steps/s={1 / max(elapsed, 1e-9):.2f}"
                )
            emit(f"{line} {memory_fields(self.config.max_memory_gib)}")
            self.last_report = time.monotonic()

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join()


def report_measurement(result):
    setup = result["setup_seconds"]
    seconds = f"{setup:.3f}" if setup is not None else "unknown"
    emit(
        f"pilot_measurement arm={result['arm']} seed={result['seed']} "
        f"steps={result['steps']} batch={result['batch_datasets']} "
        f"setup_seconds={seconds} training_seconds={result['seconds']:.3f} "
        f"tables/s={result['tables_per_second']:.3f} wait_fraction={result['wait_fraction']:.5f} "
        f"peak_gib={result['peak_gib']:.3f} training_tflops={result['training_tflops']:.3f} "
        f"mfu={result['mfu']:.5f} max_active={result['max_active']} "
        f"above_256={result['above_256']} at_512={result['at_512']}"
    )


def check_peak(qualified, actual):
    if qualified is not None and qualified < 64 <= actual:
        raise RuntimeError("Stage A reached 64 GiB without activation checkpointing")


def scheduled_work(ledger, config, count):
    """Count GEMM and attention FLOPs for each consumed slot using its actual width and head."""
    work = {}
    widths = []
    d = config.cell_width
    w = 4 * d
    m = config.inducing_states
    n, c = 4096, 3072

    def block(q, k, width):
        return 2 * ((6 * q + 2 * k) * width**2 + 2 * q * k * width)

    with ledger.open() as stream:
        for line in stream:
            row = json.loads(line)
            i = row["slot"]
            if i is None:
                continue
            if type(i) is not int or i < 0 or i in work:
                raise ValueError("invalid or duplicate slot")
            f = row["active"]
            regression = row["task_type"] == "regression"
            if (
                type(f) is not int
                or not 1 <= f <= 512
                or row["task_type"] not in ("binary", "multiclass", "regression")
            ):
                raise ValueError("invalid width or head")
            if i < count:
                widths.append(f)
            channels = 19 if regression else config.max_classes
            work[i] = (
                2 * n * f * (d + 3 * d * d)
                + (2 * c * (d + w) if regression else 0)
                + config.column_blocks * f * (block(m, c, d) + block(n, m, d))
                + config.row_blocks * n * block(f + 4, f + 4, d)
                + config.icl_blocks * block(n, c, w)
                + 2 * (n - c) * (w * 2 * w + 2 * w * channels)
            )
            if config.context_readout:
                work[i] += 2 * (n - c) * c * (5 * f + (1 if regression else channels))
    if count < 1 or not set(range(count)).issubset(work):
        raise ValueError("missing scheduled slot")
    return [work[i] for i in range(count)], dict(
        max_active=max(widths), above_256=sum(w > 256 for w in widths), at_512=widths.count(512)
    )


def demand(work):
    """Invert the pilot MFU convention at the actual mix of widths and heads."""
    if not work or any(type(n) is not int or n <= 0 for n in work):
        raise ValueError("expected positive forward work per task")
    mean = sum(work) / len(work)
    peak_rate = 312e12 / (3 * mean)
    return dict(
        mean_forward_gflops=mean / 1e9,
        training_pflops=3 * sum(work) / 1e15,
        mfu_at_3=3 / peak_rate,
        tables_s_at_30=0.30 * peak_rate,
        tables_s_at_50=0.50 * peak_rate,
    )
