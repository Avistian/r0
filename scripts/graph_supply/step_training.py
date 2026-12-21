"""Step 0f optimizer, regional compilation and direct execution evidence."""

import math
import time
from contextlib import contextmanager

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel


@contextmanager
def interval(device, *, device_sync=False):
    """Mark the training stream and retain the existing synchronization scope.

    Time between records includes host dispatch stalls. This is a stream
    span for comparison with elapsed wall time, never an MFU numerator.
    """
    info = {}
    if device.type == "cpu":
        yield info
        return
    stream = torch.cuda.current_stream(device)
    first, last = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    first.record(stream)
    yield info
    last.record(stream)
    if device_sync:
        torch.cuda.synchronize(device)
    else:
        stream.synchronize()
    duration = first.elapsed_time(last) / 1000
    if not 0 < duration < math.inf:
        raise ValueError("invalid CUDA event interval")
    info["cuda_span_s"] = duration


class FusedAdamW(torch.optim.AdamW):
    """FP32 master state and a fresh cosine clock at the start of each stage."""

    def __init__(self, net, *, steps=10000, peak=0.001):
        if steps < 2 or not 0 < peak <= 0.01:
            raise ValueError("invalid optimizer schedule")
        self.steps = steps
        self.peak = peak
        super().__init__(net.parameters(), lr=peak, weight_decay=0.01, fused=True)

    def prepare(self, step):
        if not 1 <= step <= self.steps:
            raise ValueError("optimizer outside requested stage")
        ramp = max(1, round(0.01 * self.steps))
        phase = (step - ramp) / (self.steps - ramp)
        multiplier = step / ramp if step <= ramp else 0.1 + 0.45 * (1 + math.cos(math.pi * phase))
        for group in self.param_groups:
            group["lr"] = self.peak * multiplier


def compile_rows(net, *, backend="inductor"):
    """Build the repeated row blocks once, keeping both leading axes symbolic.

    Keep Python checks, variable tile counts and the last CLS-only projection
    outside those graphs. Fullgraph rejects graph breaks in a compiled block.
    """
    blocks = list(net.row)
    if len(blocks) > 1:
        blocks.pop()
    for block in blocks:
        block.compile(backend=backend, fullgraph=True, dynamic=True)
    return len(blocks)


def flash():
    return sdpa_kernel(SDPBackend.FLASH_ATTENTION)


def verify_attention(keys):
    if any(
        "for_cpu" in k
        or "attention_math" in k
        or "efficient_attention" in k
        or "cudnn_attention" in k
        for k in keys
    ):
        raise ValueError("unexpected attention backend")
    evidence = (
        any("flash_attention" in k and "backward" not in k for k in keys),
        any("flash_attention" in k and "backward" in k for k in keys),
        any("CompiledFunction" in k and "Backward" not in k for k in keys),
        any("CompiledFunctionBackward" in k for k in keys),
    )
    if not all(evidence):
        raise ValueError(f"missing Flash or compiler proof {evidence}")


def verify(keys):
    verify_attention(keys)
    if not any("_fused_adamw_" in k for k in keys):
        raise ValueError("missing fused optimizer proof")


def proof(trainer, batch, options, emit, *, compile_fn=compile_rows, trace_device=False):
    from torch.profiler import ProfilerActivity, profile

    from . import a100

    print("stage=training compiling", flush=True)
    started = time.monotonic()
    count = compile_fn(trainer.net)
    with flash():
        update = a100.warm(trainer, batch, options, 1)
        torch.cuda.synchronize()
        duration = time.monotonic() - started
        print(f"stage=training first_update seconds={duration:.6f}", flush=True)
        emit(
            dict(
                section="warmup",
                name="compiled",
                compiled_blocks=count,
                seconds=duration,
                **update,
                **a100.memory(),
            )
        )
        activities = [ProfilerActivity.CPU]
        if trace_device:
            activities.append(ProfilerActivity.CUDA)
        with profile(activities=activities) as trace:
            result = trainer.update(batch, step=2, **options)
            torch.cuda.synchronize()
    records = {
        r.key: r.count
        for r in trace.key_averages()
        if any(
            tag in r.key
            for tag in ("attention", "CompiledFunction", "_fused_adamw_", "Torch-Compiled")
        )
    }
    emit(dict(section="dispatch", records=records, **result))
    verify(records)
    print(f"stage=verification flash=True fused_adamw=True compiled_blocks={count}", flush=True)
