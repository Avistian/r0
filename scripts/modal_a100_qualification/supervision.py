"""Bounded local subprocesses and file custody; no provider APIs."""

import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path
from typing import Any


def files(root: Path) -> list[Path]:
    result = []
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"artifact symlinks are not supported: {path}")
        if path.is_file():
            result.append(path)
    return sorted(result)


def tree_bytes(root: Path) -> int:
    total = 0
    for path in files(root):
        with suppress(FileNotFoundError):
            total += path.stat().st_size
    return total


def terminate_tree(process: subprocess.Popen[Any]) -> None:
    pending, known = [process.pid], set()
    while pending:
        pid = pending.pop()
        if pid in known:
            continue
        known.add(pid)
        for path in Path(f"/proc/{pid}/task").glob("*/children"):
            with suppress(FileNotFoundError):
                pending.extend(int(value) for value in path.read_text().split())
    # Descendant supervisors may create their own sessions/process groups.
    for pid in reversed(list(known)):
        with suppress(ProcessLookupError):
            if os.getpgid(pid) == pid:
                os.killpg(pid, signal.SIGKILL)
            else:
                os.kill(pid, signal.SIGKILL)
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait(timeout=10)


def run_command(
    command: list[str],
    *,
    cwd: Path,
    log: Path,
    workspace: Path,
    deadline: float,
    max_bytes: int,
    environment: dict[str, str],
) -> dict[str, Any]:
    started = time.monotonic()
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("xb") as output, log.open("rb") as reader:
        # Keep the raw stream in the artifact. Only expose numeric progress to live logs.
        progress = re.compile(
            rb"train step=\d+/\d+ loss=[0-9.e+-]+ lr=[0-9.e+-]+ grad=[0-9.e+-]+ "
            rb"tasks=\d+ tasks/s=[0-9.]+ steps/s=[0-9.]+ attempt=[a-f0-9]{8}\n"
        )

        def forward() -> None:
            # Bound work between deadline checks even for noisy subprocesses.
            for _ in range(128):
                offset = reader.tell()
                line = reader.readline(4096)
                if len(line) < 4096 and not line.endswith(b"\n"):
                    reader.seek(offset)
                    return
                if progress.fullmatch(line):
                    with suppress(OSError):
                        print(f"[{log.stem}] {line.decode().strip()}", flush=True)

        process = subprocess.Popen(
            [sys.executable, str(Path(__file__).with_name("supervisor_worker.py")), *command],
            cwd=cwd,
            env=environment,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            while process.poll() is None:
                if time.monotonic() >= deadline:
                    raise TimeoutError("qualification step/phase deadline exceeded")
                if tree_bytes(workspace) > max_bytes:
                    raise RuntimeError("qualification workspace byte allowance exceeded")
                forward()
                time.sleep(0.1)
            forward()
            if process.returncode != 0:
                raise RuntimeError(f"command exited {process.returncode}; retain {log}")
            if tree_bytes(workspace) > max_bytes:
                raise RuntimeError("qualification workspace byte allowance exceeded")
            return {
                "command": command,
                "returncode": process.returncode,
                "seconds": time.monotonic() - started,
            }
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGTERM)
                try:
                    process.wait(timeout=7)
                except subprocess.TimeoutExpired:
                    terminate_tree(process)
                    raise RuntimeError(
                        "owned command supervisor could not clean up within deadline"
                    ) from None


def snapshot(source: Path, destination: Path, *, max_bytes: int, deadline: float) -> dict[str, Any]:
    destination.mkdir(parents=True, exist_ok=False)
    total, hashes = 0, {}
    for original in files(source):
        if time.monotonic() >= deadline:
            raise TimeoutError("artifact retention/staging deadline exceeded")
        size = original.stat().st_size
        total += size
        if total > max_bytes:
            raise RuntimeError("artifact retention/staging byte allowance exceeded")
        relative = original.relative_to(source)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        with original.open("rb") as reader, target.open("xb") as writer:
            copied = 0
            while block := reader.read(1024**2):
                if time.monotonic() >= deadline:
                    raise TimeoutError("artifact copy deadline exceeded")
                copied += len(block)
                if total - size + copied > max_bytes:
                    raise RuntimeError("artifact grew beyond retention byte allowance during copy")
                writer.write(block)
                digest.update(block)
            writer.flush()
            os.fsync(writer.fileno())
        if original.stat().st_size != size or target.stat().st_size != size:
            raise ValueError("artifact changed while copying")
        hashes[relative.as_posix()] = digest.hexdigest()
    return {"bytes": total, "sha256": hashes}


def verify_snapshot(root: Path, receipt: dict[str, Any], *, deadline: float) -> None:
    actual = {path.relative_to(root).as_posix() for path in files(root)}
    if actual != set(receipt["sha256"]):
        raise ValueError("retained snapshot file set changed")
    for relative, expected in receipt["sha256"].items():
        digest = hashlib.sha256()
        with (root / relative).open("rb") as handle:
            while block := handle.read(1024**2):
                if time.monotonic() >= deadline:
                    raise TimeoutError("snapshot verification deadline exceeded")
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"retained snapshot hash mismatch: {relative}")


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        handle.write(json.dumps(value, indent=2, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
