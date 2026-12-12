"""Owned persistent optional worker with bounded transport and failure cleanup."""

import contextlib
import json
import math
import os
import select
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Self, cast

import numpy as np

from r0.modules.generation.lib.official_config import (
    TABICL_COMMIT,
    TabICLv2Config,
    canonical,
    fingerprint,
)
from r0.modules.generation.lib.official_task import native_task
from r0.modules.generation.lib.official_transport import validate_transport
from r0.modules.priors import TrainingTask


def process_tree_rss(pid: int) -> int:
    pending, total = [pid], 0
    seen: set[int] = set()
    while pending:
        item = pending.pop()
        if item in seen:
            continue
        seen.add(item)
        try:
            for line in Path(f"/proc/{item}/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    total += int(line.split()[1]) * 1024
            for children in Path(f"/proc/{item}/task").glob("*/children"):
                with contextlib.suppress(FileNotFoundError, ProcessLookupError):
                    pending.extend(int(child) for child in children.read_text().split())
        except (FileNotFoundError, ProcessLookupError):
            # /proc can report ESRCH after open when an observed process exits.
            pass
    return total


class TabICLv2Generator:
    """One persistent CPU process. Calls serialize; no global worker or RNG cache."""

    def __init__(self, config: TabICLv2Config) -> None:
        if type(config) is not TabICLv2Config:
            raise ValueError("requires an exact TabICLv2Config")
        if not Path("/proc/self/status").is_file():
            raise RuntimeError("official worker supervision currently requires Linux /proc")
        self.config = config
        self._temporary = tempfile.TemporaryDirectory(prefix="r0-official-tabicl-")
        self._folder = Path(self._temporary.name)
        self._lock = threading.Lock()
        self._lifecycle = threading.Lock()
        self._process: subprocess.Popen[bytes] | None = None
        self._closed = False
        self._provenance: dict[str, Any] | None = None
        self._last_failure: dict[str, Any] | None = None
        self._metrics: dict[str, float] = {
            "setup_seconds": 0,
            "native_generation_seconds": 0,
            "transport_validation_seconds": 0,
            "task_wall_seconds": 0,
            "worker_starts": 0,
            "failures": 0,
            "peak_rss_bytes": 0,
        }
        try:
            self._start()
        except BaseException:
            self.close()
            raise

    @property
    def count(self) -> int:
        return self.config.count

    @property
    def estimated_task_bytes(self) -> int:
        # Includes canonical arrays, Python Episode rows, and temporary copies.
        return 128 * self.config.rows * (self.config.features + 4)

    @property
    def identity(self) -> str:
        return fingerprint({"config": self.config.document(), "source": self._provenance})

    @property
    def metrics(self) -> dict[str, float]:
        return dict(self._metrics)

    @property
    def last_failure(self) -> dict[str, Any] | None:
        """Bounded latest attempt receipt; callers may archive it after each failure."""
        return None if self._last_failure is None else dict(self._last_failure)

    def _start(self) -> None:
        started = time.monotonic()
        environment = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "PYTHONHASHSEED": "0",
            "PYTHONDONTWRITEBYTECODE": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "GIT_OPTIONAL_LOCKS": "0",
        }
        with self._lifecycle:
            if self._closed:
                raise RuntimeError("official generator is closed")
            self._process = subprocess.Popen(
                [
                    sys.executable,
                    str(Path(__file__).with_name("official_worker.py")),
                    canonical(self.config.document()),
                    str(self._folder),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=environment,
                start_new_session=True,
            )
        response = self._receive(self.config.startup_seconds)
        if response.get("status") != "ready" or response.get("source_commit") != TABICL_COMMIT:
            raise ValueError("native worker source identity or startup response mismatch")
        if not isinstance(response.get("environment"), dict) or not isinstance(
            response.get("native_settings"), dict
        ):
            raise ValueError("native worker omitted environment/settings provenance")
        provenance = {
            key: response[key] for key in ("source_commit", "environment", "native_settings")
        }
        if self._provenance is not None and provenance != self._provenance:
            raise ValueError("native source environment changed on worker restart")
        self._provenance = provenance
        self._metrics["setup_seconds"] += time.monotonic() - started
        self._metrics["worker_starts"] += 1

    def _receive(self, seconds: float) -> dict[str, Any]:
        process = self._process
        assert process is not None
        assert process.stdout is not None
        deadline = time.monotonic() + seconds
        data = bytearray()
        while time.monotonic() < deadline:
            rss = process_tree_rss(process.pid)
            self._metrics["peak_rss_bytes"] = max(self._metrics["peak_rss_bytes"], rss)
            if rss > self.config.rss_bytes:
                raise RuntimeError("official worker RSS budget exceeded")
            output = self._folder / "output.npz"
            if output.exists() and output.stat().st_size > self.config.max_transport_bytes:
                raise RuntimeError("official worker transport storage budget exceeded")
            if select.select([process.stdout], [], [], 0.05)[0]:
                chunk = os.read(process.stdout.fileno(), 4096)
                if not chunk:
                    raise RuntimeError("official worker exited before its response")
                data.extend(chunk)
                if len(data) > 65536:
                    raise RuntimeError("official worker response exceeds JSON budget")
                if b"\n" in data:
                    decoded: object = json.loads(data)
                    if type(decoded) is not dict:
                        raise ValueError("official worker response must be an object")
                    response = cast(dict[str, Any], decoded)
                    if response.get("status") == "error":
                        raise RuntimeError(f"official worker: {response.get('error')}")
                    return response
            elif process.poll() is not None:
                raise RuntimeError("official worker exited before its response")
        raise RuntimeError("official worker deadline exceeded")

    def generate(self, task_id: int) -> TrainingTask:
        if type(task_id) is not int or not 0 <= task_id < self.count:
            raise ValueError("task identity is outside the configured finite source")
        with self._lock:
            if self._closed:
                raise RuntimeError("official generator is closed")
            started = time.monotonic()
            setup_before = self._metrics["setup_seconds"]
            try:
                if self._process is None:
                    self._start()
                process = self._process
                assert process is not None
                assert process.stdin is not None
                process.stdin.write((canonical({"task_id": task_id}) + "\n").encode())
                process.stdin.flush()
                response = self._receive(self.config.task_seconds)
                if response.get("status") != "ok" or response.get("source_commit") != TABICL_COMMIT:
                    raise ValueError("native worker completion/source mismatch")
                output = self._folder / "output.npz"
                validate_transport(output, self.config)
                with np.load(output, allow_pickle=False) as arrays:
                    assert self._provenance is not None
                    task = native_task(
                        self.config, task_id, self._provenance, response, arrays["x"], arrays["y"]
                    )
                output.unlink()
                duration = response.get("generation_seconds")
                if (
                    type(duration) not in (int, float)
                    or not math.isfinite(cast(float, duration))
                    or cast(float, duration) < 0
                ):
                    raise ValueError("native generation timing is invalid")
                duration = cast(float, duration)
                self._metrics["native_generation_seconds"] += duration
                self._metrics["transport_validation_seconds"] += max(
                    0,
                    time.monotonic()
                    - started
                    - duration
                    - (self._metrics["setup_seconds"] - setup_before),
                )
                return task
            except BaseException as error:
                self._metrics["failures"] += 1
                self._last_failure = {
                    "generator_identity": self.identity,
                    "configuration_sha256": fingerprint(self.config.document()),
                    "task_id": task_id,
                    "error_type": type(error).__name__,
                    "error": str(error)[:2000],
                    "elapsed_seconds": time.monotonic() - started,
                }
                self.cancel()
                if isinstance(error, Exception):
                    error_type = ValueError if isinstance(error, ValueError) else RuntimeError
                    raise error_type(
                        f"official task {task_id} ({self.identity}): {str(error)[:2000]}"
                    ) from error
                raise
            finally:
                self._metrics["task_wall_seconds"] += time.monotonic() - started

    def generate_batch(self, start: int, count: int) -> tuple[TrainingTask, ...]:
        if (
            type(start) is not int
            or start < 0
            or type(count) is not int
            or count < 1
            or start + count > self.count
        ):
            raise ValueError("batch exceeds finite source")
        return tuple(self.generate(task_id) for task_id in range(start, start + count))

    def cancel(self) -> None:
        """Cancel current native work; the next explicit generate can restart it."""
        with self._lifecycle:
            process, self._process = self._process, None
        if process is not None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)
            if process.stdin is not None:
                # Closing may flush a prefetched request to the worker we just killed.
                with contextlib.suppress(BrokenPipeError):
                    process.stdin.close()
            if process.stdout is not None:
                process.stdout.close()
        (self._folder / "output.npz").unlink(missing_ok=True)

    def close(self) -> None:
        with self._lifecycle:
            self._closed = True
        self.cancel()
        with self._lock:
            self._temporary.cleanup()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()
