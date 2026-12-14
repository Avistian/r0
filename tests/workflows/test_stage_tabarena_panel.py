"""Offline checks for #367 selection-panel staging."""

import hashlib
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))


def test_dry_run_is_pinned_and_creates_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    stage = importlib.import_module("stage_tabarena_panel")
    out = tmp_path / "panel"
    assert stage.main(["--dry-run", "--out", str(out)]) == 0
    plan = capsys.readouterr().out
    assert "r0-tabarena-v01" in plan
    assert "r0-367" in plan
    assert "46913.parquet" in plan
    assert "748" in plan
    assert plan.count(".parquet") == 48
    for did in (46912, 46933, 46953):
        assert f"{did}.parquet" not in plan
    assert not out.exists()
    changed = tmp_path / "changed.csv"
    changed.write_bytes(stage.DESCRIPTORS.read_bytes() + b"\n")
    monkeypatch.setattr(stage, "DESCRIPTORS", changed)
    with pytest.raises(ValueError, match="SHA-256"):
        stage.main(["--dry-run", "--out", str(out)])


class FakeOpenML:
    def __init__(self) -> None:
        self.calls: list[int] = []

    def describe(self, did: int) -> dict[str, str]:
        return dict(id=str(did), name=f"generated-{did}", version="1", default_target_attribute="y")

    def fetch(self, did: int) -> Any:
        pd = importlib.import_module("pandas")
        self.calls.append(did)
        rows, predictors = (748, 4) if did == 46913 else (907, 6)
        frame = pd.DataFrame({f"x{j}": range(rows) for j in reversed(range(predictors))})
        frame["x0"] = pd.Categorical([None, 42, *([13] * (rows - 2))])
        target = pd.Series(
            ["b", "a"] * (rows // 2) if did == 46913 else [i / 10 for i in range(rows)],
            name="y",
        )
        return SimpleNamespace(details=self.describe(did), data=frame, target=target)


def test_two_generated_tables_round_trip_and_skip(tmp_path: Path) -> None:
    stage = importlib.import_module("stage_tabarena_panel")
    reader = importlib.import_module("pyarrow.parquet")
    source = FakeOpenML()
    args = ["--only", "46913,46954", "--skip-upload", "--out", str(tmp_path)]
    assert stage.main(args, fetcher=source) == 0
    receipt = json.loads((tmp_path / "manifest.sha256.json").read_text())
    assert receipt["version"] == stage.VERSION
    assert receipt["descriptor_sha256"] == stage.SHA256
    for did, n, width in ((46913, 748, 4), (46954, 907, 6)):
        path = tmp_path / f"{did}.parquet"
        frame = reader.read_table(path)
        assert frame.shape == (n, width + 1)
        assert frame.column_names == [f"x{j}" for j in reversed(range(width))] + ["target"]
        assert frame["x0"].to_pylist()[:2] == [None, "42"]
        assert frame["target"][0].as_py() == ("b" if did == 46913 else 0.0)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        assert receipt["files"][path.name]["sha256"] == sha
        assert f"{sha}  {path.name}" in (tmp_path / "manifest.sha256").read_text()
    assert stage.main(args, fetcher=source) == 0
    assert source.calls == [46913, 46954]


class FakeVolume:
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.writes: list[str] = []
        self.reads: list[str] = []
        self.corrupt = False

    def download(self, name: str, dest: Path) -> None:
        self.reads.append(name)
        if name not in self.files:
            raise FileNotFoundError(name)
        dest.write_bytes(self.files[name] + (b"bad" if self.corrupt else b""))

    def put(self, path: Path, force: bool) -> None:
        if path.name in self.files and not force:
            raise FileExistsError(path.name)
        self.writes.append(path.name)
        self.files[path.name] = path.read_bytes()


def test_remote_conflict_and_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    stage = importlib.import_module("stage_tabarena_panel")
    source = FakeOpenML()
    remote = FakeVolume()
    args = ["--only", "46913,46954", "--out", str(tmp_path)]
    monkeypatch.delenv("I_APPROVED_PAID_RUN", raising=False)
    with pytest.raises(ValueError, match="I_APPROVED"):
        stage.main(args, fetcher=source, uploader=remote)
    assert source.calls == []
    assert remote.reads == []
    monkeypatch.setenv("I_APPROVED_PAID_RUN", "yes")
    assert stage.main(args, fetcher=source, uploader=remote) == 0
    assert set(remote.writes) == {
        "46913.parquet",
        "46954.parquet",
        "manifest.sha256.json",
        "manifest.sha256",
    }
    assert all(remote.reads.count(name) == 2 for name in remote.writes)
    remote.writes.clear()
    assert stage.main(args, fetcher=source, uploader=remote) == 0
    assert not remote.writes
    assert source.calls == [46913, 46954]
    remote.files["46954.parquet"] = b"changed"
    del remote.files["46913.parquet"]
    with pytest.raises(ValueError, match="46954.parquet"):
        stage.main(args, fetcher=source, uploader=remote)
    assert not remote.writes
    assert remote.files["46954.parquet"] == b"changed"
    assert stage.main(args + ["--force"], fetcher=source, uploader=remote) == 0
    assert remote.writes == ["46913.parquet", "46954.parquet"]
    assert "REPLACING REMOTE 46954.parquet" in capsys.readouterr().out
    assert all(payload == (tmp_path / name).read_bytes() for name, payload in remote.files.items())


def test_bad_download_fails_verification(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stage = importlib.import_module("stage_tabarena_panel")
    remote = FakeVolume()
    remote.corrupt = True
    monkeypatch.setenv("I_APPROVED_PAID_RUN", "yes")
    with pytest.raises(ValueError, match="download hash mismatch"):
        stage.main(
            ["--only", "46913", "--out", str(tmp_path)], fetcher=FakeOpenML(), uploader=remote
        )


@pytest.mark.parametrize(
    "problem", ["id", "name", "version", "default_target_attribute", "shape", "classes", "target"]
)
def test_source_mismatch_fails_before_publication(tmp_path: Path, problem: str) -> None:
    stage = importlib.import_module("stage_tabarena_panel")

    class Broken(FakeOpenML):
        def fetch(self, did: int) -> Any:
            data = super().fetch(did)
            if problem == "shape":
                data.data = data.data.iloc[:, :-1]
            elif problem == "classes":
                data.target.iloc[0] = "third"
            elif problem == "target":
                data.target.name = "renamed"
            else:
                data.details[problem] = "unexpected"
            return data

    with pytest.raises(ValueError, match="46913"):
        stage.main(["--only", "46913", "--out", str(tmp_path), "--skip-upload"], fetcher=Broken())
    assert not list(tmp_path.iterdir())


def test_cache_change_rejected_before_extending_panel(tmp_path: Path) -> None:
    stage = importlib.import_module("stage_tabarena_panel")
    source = FakeOpenML()
    base = ["--out", str(tmp_path), "--skip-upload", "--only"]
    stage.main(base + ["46913"], fetcher=source)
    receipt = tmp_path / "manifest.sha256.json"
    receipt.write_text(receipt.read_text().replace("generated-46913", "changed"))
    with pytest.raises(ValueError, match="changed local"):
        stage.main(base + ["46913,46954"], fetcher=source)
    assert source.calls == [46913]
