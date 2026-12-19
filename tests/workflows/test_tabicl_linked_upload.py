"""An explicitly read-only pinned bundle can use the copy already on disk."""

import hashlib
import json
import signal
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux file leases")
DATA = b"verified synthetic tables"


@pytest.fixture
def upload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[ModuleType, Path, list[str]]:
    scripts = Path(__file__).parents[2] / "scripts"
    monkeypatch.setattr(sys, "path", [str(scripts), *sys.path])
    probe = import_module("mixture367.modal_reference")
    typed = probe.typed_remote
    src = tmp_path / "source.zip"
    src.write_bytes(DATA)
    src.chmod(0o400)
    pins = dict(
        archive=hashlib.sha256(DATA).hexdigest(),
        index="b" * 64,
        size=len(DATA),
        files=10160,
    )
    monkeypatch.setattr(typed, "PINS", pins)
    audit = dict(
        spec=probe.spec("v2-typed-a"),
        schedule=dict(publications=dict(typed=pins["index"], **typed.typed_schedule.MONITORS)),
        schedule_sha256="plan",
        distinct_training_tables=10000,
    )
    (tmp_path / "ledger").write_text('{"spent_usd":"1","modeled_usd":"1"}\n')
    monkeypatch.setattr(probe, "personal_account", Mock())
    monkeypatch.setattr(probe, "preflight", Mock(return_value=audit))
    monkeypatch.setattr(probe.probe_provider, "_stage_source", Mock(return_value="revision"))
    monkeypatch.setattr(probe.probe_provider, "_submit", Mock(side_effect=AssertionError))
    monkeypatch.setenv("I_APPROVED_PAID_RUN", "yes")
    return (
        probe,
        src,
        [
            "--condition",
            "v2-typed-a",
            "--pool",
            "pool",
            "--typed-archive",
            str(src),
            "--link-readonly-archive",
            "--execute-paid-run",
            "--personal-workspace",
            "example",
            "--ledger",
            str(tmp_path / "ledger"),
            "--out",
            str(tmp_path / "out"),
            "--spent-usd",
            "2",
        ],
    )


def test_private_link_holds_the_verified_inode_until_upload_finishes(
    upload: tuple[ModuleType, Path, list[str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probe, src, args = upload
    before = signal.getsignal(signal.SIGIO)
    observed: list[Path] = []

    def read_mount(*_args: object, **kwargs: object) -> None:
        local = kwargs["typed_archive"]
        assert isinstance(local, Path)
        assert not local.is_symlink()
        assert local.samefile(src)
        assert local.name == "graph.zip"
        assert local.parent.stat().st_mode & 0o077 == 0
        observed.append(local)
        src.rename(tmp_path / "original.zip")
        src.write_bytes(b"substituted path")
        assert local.read_bytes() == DATA
        release = kwargs["finish_upload"]
        assert callable(release)
        release()
        assert not local.exists()
        assert (tmp_path / "original.zip").stat().st_nlink == 1
        assert signal.getsignal(signal.SIGIO) == before

    monkeypatch.setattr(probe.probe_provider, "_submit", read_mount)
    probe.main(args)
    assert len(observed) == 1
    assert not observed[0].exists()
    assert (tmp_path / "original.zip").read_bytes() == DATA
    assert src.read_bytes() == b"substituted path"
    assert len((tmp_path / "ledger").read_text().splitlines()) == 2
    assert json.loads((tmp_path / "out/submission.json").read_bytes())["probe"]


@pytest.mark.parametrize("problem", ["writable", "open_writer", "changed", "symlink", "aliased"])
def test_unprotected_or_changed_archive_fails_before_reservation(
    upload: tuple[ModuleType, Path, list[str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    problem: str,
) -> None:
    probe, src, args = upload
    before = signal.getsignal(signal.SIGIO)
    original = (tmp_path / "ledger").read_bytes()
    src.chmod(0o600)
    writer = src.open("r+b")
    src.chmod(0o400)
    if problem != "open_writer":
        writer.close()

    def change_after_preflight(_workspace: str) -> None:
        if problem == "writable":
            src.chmod(0o600)
        elif problem == "changed":
            src.chmod(0o600)
            src.write_bytes(b"x" * len(DATA))
            src.chmod(0o400)
        elif problem == "symlink":
            src.symlink_to(src.rename(tmp_path / "other.zip"))
        elif problem == "aliased":
            (tmp_path / "other.zip").hardlink_to(src)

    monkeypatch.setattr(probe, "personal_account", change_after_preflight)
    try:
        with pytest.raises(ValueError, match="archive|lease|mount"):
            probe.main(args)
    finally:
        writer.close()
    assert (tmp_path / "ledger").read_bytes() == original
    assert not (tmp_path / "out").exists()
    assert signal.getsignal(signal.SIGIO) == before
    assert src.exists()
    probe.probe_provider._submit.assert_not_called()


def test_failed_upload_releases_lease_without_removing_input(
    upload: tuple[ModuleType, Path, list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    probe, src, args = upload
    before = signal.getsignal(signal.SIGIO)
    monkeypatch.setattr(probe.probe_provider, "_submit", Mock(side_effect=RuntimeError("offline")))
    with pytest.raises(RuntimeError, match="offline"):
        probe.main(args)
    assert src.stat().st_nlink == 1
    assert src.read_bytes() == DATA
    assert signal.getsignal(signal.SIGIO) == before
    src.chmod(0o600)
    src.write_bytes(DATA)


def test_external_replacement_cannot_drop_the_last_copy_during_cleanup(
    upload: tuple[ModuleType, Path, list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    probe, src, args = upload

    def replace_before_spawn(*_args: object, **kwargs: object) -> None:
        updated = src.with_suffix(".updated")
        updated.write_bytes(b"other")
        updated.replace(src)
        finish = kwargs["finish_upload"]
        assert callable(finish)
        finish()
        pytest.fail("lost last link without stopping")

    monkeypatch.setattr(probe.probe_provider, "_submit", replace_before_spawn)
    with pytest.raises(ValueError, match="archive"):
        probe.main(args)
    assert src.read_bytes() == b"other"
    (recovered,) = src.parent.glob("*-recovered.zip")
    assert recovered.read_bytes() == DATA
    assert recovered.stat().st_nlink == 1


def test_breaking_a_read_lease_during_verification_aborts_before_reservation(
    upload: tuple[ModuleType, Path, list[str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    probe, src, args = upload
    before = signal.getsignal(signal.SIGIO)
    original = (tmp_path / "ledger").read_bytes()
    bundle = import_module("mixture367.typed_bundle")
    check = bundle.check_file

    def request_write(path: Path, digest: str) -> None:
        check(path, digest)
        if path.name == "graph.zip":
            # Even a writer that changes the permissions must break the lease.
            src.chmod(0o600)
            with pytest.raises(BlockingIOError):
                os.close(os.open(src, os.O_WRONLY | os.O_NONBLOCK))
            src.chmod(0o400)

    monkeypatch.setattr(bundle, "check_file", request_write)
    with pytest.raises(ValueError, match="writer requested"):
        probe.main(args)
    assert src.stat().st_nlink == 1
    assert (tmp_path / "ledger").read_bytes() == original
    assert signal.getsignal(signal.SIGIO) == before
    probe.probe_provider._submit.assert_not_called()
