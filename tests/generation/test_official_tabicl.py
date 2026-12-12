"""Optional source behavior through public generator and archive interfaces."""

import json
import os
import random
import signal
import subprocess
import time
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import training as t
from r0.modules.model import LearnerConfig


def test_official_source_rejects_invalid_shape_before_starting_a_worker(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="context"):
        g.TabICLv2Config(checkout=tmp_path, rows=16, features=2, context_rows=16, count=2)


@pytest.fixture
def external_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[subprocess.Popen[Any]]:
    fixture = tmp_path / "provider.py"
    fixture.write_text(
        (Path(__file__).parents[1] / "fixtures/official_tabicl_worker.py.txt").read_text()
    )
    launch = subprocess.Popen
    processes: list[subprocess.Popen[Any]] = []

    def boundary(command: Any, *args: Any, **kwargs: Any) -> subprocess.Popen[Any]:
        if (
            type(command) is list
            and len(cast(list[Any], command)) > 1
            and str(cast(list[Any], command)[1]).endswith("official_worker.py")
        ):
            command = cast(list[Any], command)
            command = [command[0], str(fixture), *command[2:]]
            process = launch(command, *args, **kwargs)
            processes.append(process)
            return process
        return launch(cast(Any, command), *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", boundary)
    return processes


def test_persistent_source_replays_tasks_and_roundtrips_without_oracle_claims(
    tmp_path: Path, external_worker: list[subprocess.Popen[Any]]
) -> None:
    config = g.TabICLv2Config(checkout=tmp_path, rows=16, features=2, context_rows=8, count=3)
    with g.TabICLv2Generator(config) as generator:
        first = generator.generate(0)
        second = generator.generate(1)
        replay = generator.generate(0)
        assert first.source_task_id == replay.source_task_id
        torch.testing.assert_close(first.inputs, replay.inputs, rtol=0, atol=0)
        assert first.source_task_id != second.source_task_id
        assert first.scores.shape == (16, 0)
        assert first.probabilities is None
        assert first.inputs.dtype == torch.float64
        path = tmp_path / "tasks.zip"
        g.save_group(path, [(0, first)], max_bytes=1024**2)
        restored = tuple(g.load_group(path))[0]
        assert restored.episode() == first.episode()
        assert restored.source_task_id == first.source_task_id
        assert len(external_worker) == 1
    assert external_worker[0].poll() is not None


def test_training_source_keeps_pending_batch_until_acknowledged_and_restores_it(
    tmp_path: Path, external_worker: list[subprocess.Popen[Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    config = g.TabICLv2Config(checkout=tmp_path, rows=16, features=2, context_rows=8, count=6)
    source = t.TabICLv2TaskSource(g.TabICLv2Generator(config), batch_size=2, prefetch_batches=1)
    first = source.next_batch()
    assert source.next_batch() is first
    pending = source.state_dict()
    # Cancellation can kill the worker with a prefetched request still buffered.
    process = external_worker[0]
    assert process.stdin is not None
    close = process.stdin.close

    def close_with_broken_pipe() -> None:
        close()
        raise BrokenPipeError

    monkeypatch.setattr(process.stdin, "close", close_with_broken_pipe)
    source.close()
    assert process.stdout is not None
    assert process.stdout.closed
    restored = t.TabICLv2TaskSource(g.TabICLv2Generator(config), batch_size=2, prefetch_batches=1)
    restored.restore(pending)
    assert restored.next_batch() == first
    restored.acknowledge()
    assert restored.state_dict()["position"] == 2
    assert restored.next_batch() != first
    restored.close()
    assert all(process.poll() is not None for process in external_worker)


def test_native_class_vocabulary_is_inferred_per_dataset(
    tmp_path: Path, external_worker: list[subprocess.Popen[Any]]
) -> None:
    config = g.TabICLv2Config(
        checkout=tmp_path,
        rows=18,
        features=2,
        context_rows=9,
        count=2,
        task="classification",
        max_classes=3,
    )
    with g.TabICLv2Generator(config) as generator:
        binary, multiclass = generator.generate_batch(0, 2)
    assert binary.task_type == "binary"
    assert multiclass.task_type == "multiclass"
    assert binary.classes == ("0", "1")
    assert multiclass.classes == ("0", "1", "2")
    assert multiclass.targets.dtype == torch.int64
    assert len(external_worker) == 1


@pytest.mark.parametrize(
    ("mode", "message"),
    [
        ("nan", "finite"),
        ("crash", "exited"),
        ("hang", "deadline"),
        ("wrong-seed", "seed"),
        ("wrong-context-type", "context"),
    ],
)
def test_failed_native_task_is_bounded_and_does_not_advance_source(
    tmp_path: Path,
    external_worker: list[subprocess.Popen[Any]],
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    message: str,
) -> None:
    monkeypatch.setenv("R0_TABICL_FIXTURE_MODE", mode)
    config = g.TabICLv2Config(
        checkout=tmp_path,
        rows=16,
        features=2,
        context_rows=8,
        count=2,
        task_seconds=0.25,
    )
    with t.TabICLv2TaskSource(g.TabICLv2Generator(config), batch_size=1) as source:
        with pytest.raises((ValueError, RuntimeError), match=message):
            source.next_batch()
        assert source.state_dict()["position"] == 0
        assert source.state_dict()["pending"] is None
        assert all(process.poll() is not None for process in external_worker)


def test_source_rejects_checkpoint_from_different_seed(
    tmp_path: Path, external_worker: list[subprocess.Popen[Any]]
) -> None:
    config = g.TabICLv2Config(checkout=tmp_path, rows=16, features=2, context_rows=8, count=2)
    with t.TabICLv2TaskSource(g.TabICLv2Generator(config), batch_size=1) as first:
        state = first.state_dict()
    other = g.TabICLv2Config(
        checkout=tmp_path,
        rows=16,
        features=2,
        context_rows=8,
        count=2,
        seed=999,
    )
    with (
        t.TabICLv2TaskSource(g.TabICLv2Generator(other), batch_size=1) as second,
        pytest.raises(ValueError, match="incompatible"),
    ):
        second.restore(state)
    assert all(process.poll() is not None for process in external_worker)


def test_shared_training_acknowledges_batches_and_resumes_official_source(
    tmp_path: Path, external_worker: list[subprocess.Popen[Any]]
) -> None:
    native = g.TabICLv2Config(checkout=tmp_path, rows=16, features=2, context_rows=8, count=4)
    config = t.TrainingConfig(max_steps=2, tracking="disabled", model=LearnerConfig(max_queries=8))
    source = t.TabICLv2TaskSource(g.TabICLv2Generator(native), batch_size=2)
    first = t.run_training(config, tmp_path / "run", source=source, stop_after=1)
    assert first["steps"] == 1
    restored = t.TabICLv2TaskSource(g.TabICLv2Generator(native), batch_size=2)
    result = t.run_training(
        config,
        tmp_path / "run",
        source=restored,
        resume=Path(first["checkpoint"]),
    )
    assert result["status"] == "PASS"
    assert result["steps"] == 2
    assert restored.state_dict()["position"] == 4
    assert all(process.poll() is not None for process in external_worker)


def test_optional_worker_preserves_parent_random_streams(
    tmp_path: Path, external_worker: list[subprocess.Popen[Any]]
) -> None:
    python_before = random.getstate()
    numpy_before = np.random.get_state()  # noqa: NPY002 -- check untouched global stream
    torch_before = torch.get_rng_state().clone()
    config = g.TabICLv2Config(checkout=tmp_path, rows=16, features=2, context_rows=8, count=1)
    with g.TabICLv2Generator(config) as generator:
        generator.generate(0)
    assert random.getstate() == python_before
    numpy_after = np.random.get_state()  # noqa: NPY002 -- check untouched global stream
    assert numpy_before[0] == numpy_after[0]
    np.testing.assert_array_equal(numpy_before[1], numpy_after[1])
    assert numpy_before[2:] == numpy_after[2:]
    assert torch.equal(torch_before, torch.get_rng_state())
    assert all(process.poll() is not None for process in external_worker)


def test_task_receipt_retains_full_entropy_seed_and_validates_native_echo(
    tmp_path: Path, external_worker: list[subprocess.Popen[Any]]
) -> None:
    config = g.TabICLv2Config(checkout=tmp_path, rows=16, features=2, context_rows=8, count=2)
    with g.TabICLv2Generator(config) as generator:
        first, second = generator.generate_batch(0, 2)
    seed = json.loads(first.recipe_json)["seed_receipt"]
    assert len(seed["sha256"]) == 64
    assert len(seed["numpy"]) == 8
    assert seed["python"] > 2**64
    assert seed != json.loads(second.recipe_json)["seed_receipt"]
    assert len(external_worker) == 1


def test_buffer_admission_closes_worker_before_any_generation(
    tmp_path: Path, external_worker: list[subprocess.Popen[Any]]
) -> None:
    config = g.TabICLv2Config(checkout=tmp_path, rows=16, features=2, context_rows=8, count=1)
    with pytest.raises(ValueError, match="memory budget"):
        t.TabICLv2TaskSource(g.TabICLv2Generator(config), max_buffer_bytes=1)
    assert all(process.poll() is not None for process in external_worker)


def test_optional_source_rejects_an_unpinned_checkout_before_importing_it(tmp_path: Path) -> None:
    config = g.TabICLv2Config(checkout=tmp_path, rows=16, features=2, context_rows=8, count=1)
    with pytest.raises(RuntimeError, match="official worker"):
        g.TabICLv2Generator(config)


def test_repeated_fetch_after_failure_raises_without_blocking_or_skipping(
    tmp_path: Path,
    external_worker: list[subprocess.Popen[Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("R0_TABICL_FIXTURE_MODE", "crash")
    config = g.TabICLv2Config(checkout=tmp_path, rows=16, features=2, context_rows=8, count=2)

    def blocked(_signum: int, _frame: object) -> None:
        raise AssertionError("repeated failed fetch blocked instead of returning its failure")

    with t.TabICLv2TaskSource(g.TabICLv2Generator(config), batch_size=1) as source:
        with pytest.raises(RuntimeError, match="exited"):
            source.next_batch()
        handler = signal.signal(signal.SIGALRM, blocked)
        signal.setitimer(signal.ITIMER_REAL, 1)
        try:
            with pytest.raises(RuntimeError, match="exited"):
                source.next_batch()
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, handler)
        assert source.state_dict()["position"] == 0
    assert len(external_worker) == 1


def test_native_array_headers_are_validated_before_any_allocation(
    tmp_path: Path,
    external_worker: list[subprocess.Popen[Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("R0_TABICL_FIXTURE_MODE", "bad-header")

    def forbidden_load(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("array allocation attempted before native header validation")

    monkeypatch.setattr(np, "load", forbidden_load)
    config = g.TabICLv2Config(checkout=tmp_path, rows=16, features=2, context_rows=8, count=1)
    with g.TabICLv2Generator(config) as generator, pytest.raises(ValueError, match="header|shape"):
        generator.generate(0)
    assert all(process.poll() is not None for process in external_worker)


def test_restored_cursor_must_be_an_acknowledged_batch_boundary(
    tmp_path: Path, external_worker: list[subprocess.Popen[Any]]
) -> None:
    config = g.TabICLv2Config(checkout=tmp_path, rows=16, features=2, context_rows=8, count=5)
    with t.TabICLv2TaskSource(g.TabICLv2Generator(config), batch_size=2) as source:
        invalid = {**source.state_dict(), "position": 1}
        with pytest.raises(ValueError, match="checkpoint"):
            source.restore(invalid)
        source.restore({**source.state_dict(), "position": 5})
        with pytest.raises(StopIteration):
            source.next_batch()
    assert all(process.poll() is not None for process in external_worker)


def test_failed_batch_retains_exact_failed_task_identity(
    tmp_path: Path,
    external_worker: list[subprocess.Popen[Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("R0_TABICL_FIXTURE_MODE", "fail-second")
    config = g.TabICLv2Config(checkout=tmp_path, rows=16, features=2, context_rows=8, count=3)
    with g.TabICLv2Generator(config) as generator:
        with pytest.raises(RuntimeError, match="task 1"):
            generator.generate_batch(0, 3)
        failure = generator.last_failure
        assert failure is not None
        assert failure["task_id"] == 1
        assert failure["generator_identity"] == generator.identity
        assert failure["error_type"] == "RuntimeError"
        assert generator.metrics["failures"] == 1
    assert all(process.poll() is not None for process in external_worker)


def test_episode_conversion_failure_is_terminal_until_restore(
    tmp_path: Path, external_worker: list[subprocess.Popen[Any]]
) -> None:
    class BrokenEpisodeGenerator(g.TabICLv2Generator):
        def generate_batch(self, start: int, count: int) -> Any:
            return tuple(
                replace(task, inputs=torch.full_like(task.inputs, float("nan")))
                for task in super().generate_batch(start, count)
            )

    config = g.TabICLv2Config(checkout=tmp_path, rows=16, features=2, context_rows=8, count=3)
    with t.TabICLv2TaskSource(BrokenEpisodeGenerator(config), batch_size=1) as source:
        for _ in range(2):
            with pytest.raises(ValueError, match="finite"):
                source.next_batch()
        assert source.state_dict()["position"] == 0
    assert all(process.poll() is not None for process in external_worker)


def test_cancellation_kills_descendants_after_worker_leader_has_exited(
    tmp_path: Path,
    external_worker: list[subprocess.Popen[Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    child_file = tmp_path / "child.pid"
    monkeypatch.setenv("R0_TABICL_FIXTURE_MODE", "orphan")
    monkeypatch.setenv("R0_TABICL_CHILD_PID_FILE", str(child_file))
    config = g.TabICLv2Config(checkout=tmp_path, rows=16, features=2, context_rows=8, count=1)
    with g.TabICLv2Generator(config) as generator, pytest.raises(RuntimeError, match="exited"):
        generator.generate(0)
    child_pid = int(child_file.read_text())
    try:
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            status = Path(f"/proc/{child_pid}/status")
            try:
                observed = status.read_text()
            except (FileNotFoundError, ProcessLookupError):
                # Reaping can occur before open or during the /proc read itself.
                break
            if "State:\tZ" in observed:
                break
            time.sleep(0.01)
        else:
            pytest.fail("orphaned native descendant survived process-group cancellation")
    finally:
        with suppress(ProcessLookupError):
            os.kill(child_pid, signal.SIGKILL)
    assert all(process.poll() is not None for process in external_worker)


@pytest.mark.parametrize("entry", ["status", "children"])
def test_native_supervision_tolerates_process_disappearing_during_proc_read(
    tmp_path: Path,
    external_worker: list[subprocess.Popen[Any]],
    monkeypatch: pytest.MonkeyPatch,
    entry: str,
) -> None:
    original = Path.read_text
    injected: list[str] = []

    def read(path: Path, *args: Any, **kwargs: Any) -> str:
        if (
            not injected
            and external_worker
            and path.is_relative_to(Path(f"/proc/{external_worker[0].pid}"))
            and path.name == entry
        ):
            injected.append(str(path))
            raise ProcessLookupError("process disappeared during proc read")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    config = g.TabICLv2Config(checkout=tmp_path, rows=16, features=2, context_rows=8, count=1)
    with g.TabICLv2Generator(config) as generator:
        assert generator.generate(0).inputs.shape == (16, 2)
    assert len(injected) == 1
    assert all(process.poll() is not None for process in external_worker)


def test_native_supervision_does_not_hide_other_proc_read_errors(
    tmp_path: Path,
    external_worker: list[subprocess.Popen[Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = Path.read_text

    def read(path: Path, *args: Any, **kwargs: Any) -> str:
        if external_worker and path == Path(f"/proc/{external_worker[0].pid}/status"):
            raise PermissionError("proc read denied")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    config = g.TabICLv2Config(checkout=tmp_path, rows=16, features=2, context_rows=8, count=1)
    with pytest.raises(PermissionError, match="denied"), g.TabICLv2Generator(config) as generator:
        generator.generate(0)
    assert all(process.poll() is not None for process in external_worker)
