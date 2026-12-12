"""Actual target identity and bounded sampled GPU telemetry, never occupancy claims."""

import csv
import importlib
import math
import os
import platform
import shutil
import statistics
import subprocess
from pathlib import Path
from typing import Any

from modal_a100_qualification.supervision import terminate_tree


def optional_text(path: str) -> str:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return "UNKNOWN"


def hardware(*, gpu: bool) -> dict[str, Any]:
    torch: Any = importlib.import_module("torch")
    result: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
        "cpu_memory": Path("/proc/meminfo").read_text(),
        "cpu_count": os.cpu_count(),
        "cpu_affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else "UNKNOWN",
        "cpu_models": sorted(
            {
                line.split(":", 1)[1].strip()
                for line in optional_text("/proc/cpuinfo").splitlines()
                if ":" in line
                and line.split(":", 1)[0].strip() in ("model name", "Hardware", "Processor")
            }
        )
        or "UNKNOWN",
        "cgroup_membership": optional_text("/proc/self/cgroup"),
        "cgroup_limits": {
            name: optional_text(path)
            for name, path in {
                "cpu_max": "/sys/fs/cgroup/cpu.max",
                "memory_max": "/sys/fs/cgroup/memory.max",
                "cpuset_effective": "/sys/fs/cgroup/cpuset.cpus.effective",
                "v1_cpu_quota": "/sys/fs/cgroup/cpu/cpu.cfs_quota_us",
                "v1_cpu_period": "/sys/fs/cgroup/cpu/cpu.cfs_period_us",
                "v1_memory_limit": "/sys/fs/cgroup/memory/memory.limit_in_bytes",
            }.items()
        },
        "gpu": "NOT_ALLOCATED",
        "gpu_telemetry": "NOT_MEASURED",
    }
    if gpu:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise ValueError("exactly one CUDA device is required; no CPU fallback")
        device = torch.cuda.get_device_properties(0)
        if "A100" not in device.name or device.total_memory < 75 * 1024**3:
            raise ValueError("qualification requires the actual A100 80GB-class device")
        if not torch.cuda.is_bf16_supported():
            raise ValueError("target must support the declared A100 BF16 execution path")
        result.update(
            gpu=device.name,
            gpu_bytes=device.total_memory,
            capability=list(torch.cuda.get_device_capability(0)),
            bf16=True,
        )
    return result


class GPUTrace:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.process: subprocess.Popen[bytes] | None = None
        self.output: Any = None
        self.reason = "nvidia-smi unavailable"
        executable = shutil.which("nvidia-smi")
        if executable:
            self.output = path.open("xb")
            try:
                self.process = subprocess.Popen(
                    [
                        executable,
                        "--query-gpu=timestamp,index,name,uuid,driver_version,memory.total,memory.used,utilization.gpu",
                        "--format=csv,noheader,nounits",
                        "--loop=1",
                    ],
                    env={**os.environ, "TZ": "UTC"},
                    stdout=self.output,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                self.reason = "sampling started"
            except OSError as error:
                self.output.close()
                self.reason = str(error)

    def close(self) -> dict[str, Any]:
        if self.process is not None:
            terminate_tree(self.process)
        if self.output is not None:
            self.output.close()
        samples: list[float] = []
        memory: list[float] = []
        if self.path.exists():
            for row in csv.reader(self.path.read_text().splitlines()):
                if len(row) != 8:
                    continue
                try:
                    utilization, used = float(row[7]), float(row[6])
                    if (
                        math.isfinite(utilization)
                        and 0 <= utilization <= 100
                        and math.isfinite(used)
                    ):
                        samples.append(utilization)
                        memory.append(used)
                except ValueError:
                    continue
        return {
            "status": "SAMPLED" if samples else "UNKNOWN",
            "samples": len(samples),
            "median_gpu_utilization_percent": statistics.median(samples) if samples else None,
            "maximum_memory_used_mib": max(memory) if memory else None,
            "diagnostic": self.reason,
            "scope": "One-second device utilization samples across staging/setup/training; "
            "not kernel occupancy or proof of maximum achievable throughput.",
        }
