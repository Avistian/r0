"""Timing and work accounting for the four-arm pilot."""

import contextlib
import json
import sys


def emit(line):
    """Logging must not turn a verified run into a retry."""
    with contextlib.suppress(OSError):
        print(line, file=sys.stderr, flush=True)


def memory_progress(step):
    import torch

    emit(
        f"stage=training step={step} allocated_gib={torch.cuda.memory_allocated() / 2**30:.3f} "
        f"reserved_gib={torch.cuda.memory_reserved() / 2**30:.3f} "
        f"peak_gib={torch.cuda.max_memory_allocated() / 2**30:.3f}"
    )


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
