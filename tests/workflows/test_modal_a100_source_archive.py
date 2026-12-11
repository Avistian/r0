"""Local packaging reproduces provider symlink dereferencing without provider calls."""

import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))


def repository(root: Path) -> str:
    root.mkdir()
    subprocess.run(["git", "init", "--quiet", str(root)], check=True)
    (root / "CONTEXT.md").write_text("Fixture context\n")
    (root / "GLOSSARY.md").symlink_to("CONTEXT.md")
    (root / "runner.sh").write_text("#!/bin/sh\nexit 0\n")
    (root / "runner.sh").chmod(0o755)
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "--quiet",
            "-m",
            "fixture",
        ],
        check=True,
    )
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def test_archive_preserves_symlink_modes_and_git_identity(tmp_path: Path) -> None:
    module = importlib.import_module("modal_a100_qualification.source_archive")
    source = tmp_path / "source"
    revision = repository(source)
    archive = tmp_path / "source.tar"
    receipt = module.create_archive(source, archive, revision)
    assert module.verify_archive(archive, receipt) == receipt["sha256"]
    restored = tmp_path / "restored"
    restored.mkdir()
    subprocess.run(
        [
            "tar",
            "--extract",
            f"--file={archive}",
            f"--directory={restored}",
            "--same-permissions",
            "--no-same-owner",
        ],
        check=True,
    )
    assert (restored / "GLOSSARY.md").is_symlink()
    assert os.readlink(restored / "GLOSSARY.md") == "CONTEXT.md"
    assert (restored / "runner.sh").stat().st_mode & 0o111 == 0o111
    assert (restored / "CONTEXT.md").read_bytes() == (source / "CONTEXT.md").read_bytes()
    assert module.verify_source(restored, revision)["dirty_entries"] == []
    # Model the SDK directory uploader resolving a tracked symlink to file bytes.
    value = (restored / "GLOSSARY.md").read_bytes()
    (restored / "GLOSSARY.md").unlink()
    (restored / "GLOSSARY.md").write_bytes(value)
    with pytest.raises(ValueError, match="GLOSSARY.md") as error:
        module.verify_source(restored, revision)
    assert '"actual_revision"' in str(error.value)
    assert '"expected_revision"' in str(error.value)
    assert " T GLOSSARY.md" in str(error.value)


def test_archive_and_source_byte_changes_remain_rejected(tmp_path: Path) -> None:
    module = importlib.import_module("modal_a100_qualification.source_archive")
    source = tmp_path / "source"
    revision = repository(source)
    archive = tmp_path / "source.tar"
    receipt = module.create_archive(source, archive, revision)
    with archive.open("ab") as handle:
        handle.write(b"tamper")
    with pytest.raises(ValueError, match="archive changed"):
        module.verify_archive(archive, receipt)
    (source / "CONTEXT.md").write_text("changed bytes\n")
    with pytest.raises(ValueError, match="CONTEXT.md"):
        module.verify_source(source, revision)
    with pytest.raises(ValueError, match="identity changed"):
        module.create_archive(source, tmp_path / "bad.tar", revision)
    assert not (tmp_path / "bad.tar").exists()


@pytest.mark.parametrize("kind", ["external", "absolute", "hardlink"])
def test_unsafe_source_links_are_not_packaged(tmp_path: Path, kind: str) -> None:
    module = importlib.import_module("modal_a100_qualification.source_archive")
    source = tmp_path / "source"
    repository(source)
    if kind == "hardlink":
        os.link(source / "CONTEXT.md", source / "alias.md")
    elif kind == "absolute":
        (source / "alias.md").symlink_to(source / "CONTEXT.md")
    else:
        (tmp_path / "outside.md").write_text("outside fixture\n")
        (source / "alias.md").symlink_to("../outside.md")
    subprocess.run(["git", "-C", str(source), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(source),
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "--quiet",
            "-m",
            "link",
        ],
        check=True,
    )
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    with pytest.raises(ValueError, match="symlinks|hardlink"):
        module.create_archive(source, tmp_path / "unsafe.tar", revision)
