"""One separately labelled instrumented learner sample, never a throughput candidate."""

import cProfile
import io
import pstats
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import torch

from r0.modules.delivery.lib.report import write_json


@contextmanager
def capture_trace(out: Path, *, cuda: bool) -> Generator[None]:
    activities = [torch.profiler.ProfilerActivity.CPU]
    if cuda:
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    python = cProfile.Profile()
    profiler = cast(Any, torch.profiler.profile(activities=activities, record_shapes=False))
    with profiler:
        python.enable()
        try:
            yield
        finally:
            python.disable()
    profiler.export_chrome_trace(str(out / "operator-trace.json"))
    python.dump_stats(str(out / "python-profile.pstats"))
    stream = io.StringIO()
    pstats.Stats(python, stream=stream).sort_stats("cumulative").print_stats(100)
    (out / "python-profile.txt").write_text(stream.getvalue())
    copies: list[dict[str, Any]] = []
    for event in profiler.key_averages():
        if "copy" in event.key or event.key == "aten::to":
            copies.append(
                dict(
                    operator=event.key,
                    calls=event.count,
                    cpu_total_seconds=event.cpu_time_total / 1e6,
                    cpu_self_seconds=event.self_cpu_time_total / 1e6,
                    device_total_seconds=event.device_time_total / 1e6,
                )
            )
    write_json(
        out / "operator-profile.json",
        dict(
            status="COMPLETED",
            copy_operators=copies,
            scope="Instrumented diagnostic only. Inclusive operator times overlap and must not "
            "be added. Copy operators include host/device and device-local copies; use the "
            "Chrome trace memcpy direction to isolate transfers. Python cumulative times "
            "include called operations. This is not GPU occupancy or uninstrumented throughput.",
        ),
    )
