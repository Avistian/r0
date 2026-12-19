"""Source staging must not spend on a stale or changed context upload."""

import os
import sys
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize(
    "when", ["prepared", "reserved", "uploaded", "unchanged", "clock", "replaced"]
)
def test_verify_the_staged_source_before_reserving_and_spawning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    monkeypatch.setattr(sys, "path", [str(Path(__file__).parents[2] / "scripts"), *sys.path])
    provider = import_module("mixture367.probe_provider")
    typed = import_module("mixture367.typed_remote")
    events: list[str] = []
    source_path: list[Path] = []

    def stage(_plan: object, scratch: Path) -> str:
        events.append("stage")
        p = scratch / "source.tar"
        source_path.append(p)
        p.write_bytes(b"pinned")
        if when == "clock":
            t = time.time() + 300
            os.utime(p, (t, t))
        return "a" * 40

    def change(p: Path) -> None:
        p.chmod(0o600)
        p.write_bytes(b"edited")
        p.chmod(0o400)

    @contextmanager
    def linked(
        _archive: Path, scratch: Path, _plan: object
    ) -> Generator[tuple[Path, Callable[[], None]], None, None]:
        source = scratch / "source.tar"
        events.append("validate")
        assert source.read_bytes() == b"pinned"
        assert source.stat().st_mode & 0o777 == 0o400
        if when == "prepared":
            change(source)
        if when == "replaced":
            other = scratch / "replacement"
            other.write_bytes(b"pinned")
            other.chmod(0o400)
            other.replace(source)
        yield scratch / "graph.zip", Mock()
        events.append("closed")

    def reserve() -> None:
        events.append("reserve")
        if when == "reserved":
            change(source_path[0])

    def submit(
        *_args: object, scratch: Path, finish_upload: Callable[[], None], **_kwargs: object
    ) -> None:
        events.append("mount")
        source = scratch / "source.tar"
        if when == "uploaded":
            change(source)
        finish_upload()
        events.append("spawn")

    monkeypatch.setattr(typed, "linked_upload", linked)
    monkeypatch.setattr(provider, "_stage_source", stage)
    monkeypatch.setattr(provider, "_submit", submit)
    plan = dict(
        context_parent=dict(evidence_key="a" * 32),
        linked_readonly_archive=True,
        typed_archive_sha256="b" * 64,
    )

    def request() -> None:
        provider.submit(
            plan,
            b"",
            tmp_path,
            typed_archive=tmp_path / "archive",
            reserve=reserve,
            link_readonly=True,
        )

    if when == "unchanged":
        request()
        assert events == ["stage", "validate", "reserve", "mount", "closed", "spawn"]
    else:
        with pytest.raises(ValueError, match="source"):
            request()
        assert "spawn" not in events
        assert ("reserve" in events) == (when in ("reserved", "uploaded"))
        assert ("mount" in events) == (when == "uploaded")
    assert not source_path[0].exists()
