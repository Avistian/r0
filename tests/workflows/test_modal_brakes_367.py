"""Offline publication and round-trip checks for the #367 pool uploader."""

import hashlib
import importlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fixture_pool(tmp_path: Path, seed: int = 36701, *, count: int = 1) -> tuple[Path, Path]:
    root = tmp_path / "native/pool"
    ready = root / "ready"
    ready.mkdir(parents=True)
    (root / "selection.jsonl").write_bytes(b"{}\n")
    tasks: list[dict[str, str | int]] = []
    for i in range(count):
        identity = f"{i:064x}"
        (ready / f"{identity}.npz").write_bytes(b"sample")
        tasks.append({"identity": identity, "size": 6, "sha256": digest(b"sample")})
    (ready / "schedule.json").write_text(json.dumps({"tasks": tasks}))
    pub = root / "published.json"
    pub.write_text(
        json.dumps(
            {
                "version": "pilot-367-schedule-v1",
                "arm": "native",
                "seed": seed,
                "status": "READY",
                "ledger": digest(b"{}\n"),
                "schedule": digest((ready / "schedule.json").read_bytes()),
            }
        )
    )
    pins = tmp_path / "pins.json"
    pins.write_text(json.dumps({"native": digest(pub.read_bytes())}))
    return root, pins


def test_default_dry_run_lists_every_digest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    upload = importlib.import_module("mixture367.upload_pool")
    root, pins = fixture_pool(tmp_path)
    extra = root / "ready/nested/info"
    extra.parent.mkdir()
    extra.write_bytes(b"extra")
    upload.main(["--pool", str(root), "--arm", "native"], pins=pins)
    out, err = capsys.readouterr()
    assert not err
    assert "DRY RUN" in out
    assert "r0-367-pool-native" in out
    for path in root.rglob("*"):
        if path.is_file():
            assert f"{digest(path.read_bytes())}  pool/{path.relative_to(root)}" in out
    assert not (root / "manifest.sha256").exists()


@pytest.mark.parametrize(
    "change", ["publication", "ledger", "schedule", "payload", "symlink", "arm", "seed"]
)
def test_changed_or_misdirected_pool_refused(tmp_path: Path, change: str) -> None:
    upload = importlib.import_module("mixture367.upload_pool")
    root, pins = fixture_pool(tmp_path, 36702 if change == "seed" else 36701)
    if change == "symlink":
        (root / "ready/outside").symlink_to(pins)
    elif change not in ("arm", "seed"):
        path = {
            "publication": root / "published.json",
            "ledger": root / "selection.jsonl",
            "schedule": root / "ready/schedule.json",
            "payload": next(root.glob("ready/*.npz")),
        }[change]
        path.write_bytes(b"changed")
    arm = "history" if change == "arm" else "native"
    with pytest.raises(ValueError, match="pool|pin"):
        upload.main(["--pool", str(root), "--arm", arm], pins=pins)


class FakeVolume:
    def __init__(self, corrupt: str = "") -> None:
        self.files: dict[str, bytes] = {}
        self.corrupt = corrupt
        self.read: set[str] = set()

    def upload(self, files: dict[str, Path]) -> None:
        self.files.update({name: path.read_bytes() for name, path in files.items()})

    def download(self, name: str) -> list[bytes]:
        self.read.add(name)
        data = self.files[name] if name != self.corrupt else b"corrupt"
        return [data[:1], data[1:]]


def test_upload_requires_explicit_approval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    upload = importlib.import_module("mixture367.upload_pool")
    root, pins = fixture_pool(tmp_path)
    fake = FakeVolume()
    args = ["--pool", str(root), "--arm", "native"]
    monkeypatch.delenv("I_APPROVED_PAID_RUN", raising=False)
    with pytest.raises(PermissionError, match="I_APPROVED_PAID_RUN"):
        upload.main([*args, "--execute"], pins=pins, uploader=fake)
    monkeypatch.setenv("I_APPROVED_PAID_RUN", "yes")
    upload.main(args, pins=pins, uploader=fake)
    assert not fake.files
    with pytest.raises(SystemExit):
        upload.main([*args, "--execute", "--dry-run"], pins=pins, uploader=fake)
    with pytest.raises(SystemExit):
        upload.main(
            ["--arm", "revised-split", "--pool", str(root), "--execute"], pins=pins, uploader=fake
        )
    assert not fake.files


@pytest.mark.parametrize("corrupt", ["", "pool/manifest.sha256", "pool/ready/schedule.json"])
def test_verify_every_uploaded_byte(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    corrupt: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    upload = importlib.import_module("mixture367.upload_pool")
    root, pins = fixture_pool(tmp_path)
    fake = FakeVolume(corrupt)
    monkeypatch.setenv("I_APPROVED_PAID_RUN", "yes")
    args = ["--pool", str(root), "--arm", "native", "--execute"]
    if corrupt:
        with pytest.raises(ValueError, match="download"):
            upload.main(args, pins=pins, uploader=fake)
        out, err = capsys.readouterr()
        assert "VERIFIED" not in out
        assert "100%" not in err.split("Verify", 1)[1]
    else:
        upload.main([*args, "--no-progress"], pins=pins, uploader=fake)
        out, err = capsys.readouterr()
        assert not err
        assert out.startswith("VERIFIED")
        assert fake.read == fake.files.keys()
        assert fake.files["pool/published.json"] == (root / "published.json").read_bytes()
        manifest = fake.files["pool/manifest.sha256"].decode().splitlines()
        assert len(manifest) == 4
        for line in manifest:
            expected, name = line.split("  ")
            assert digest(fake.files[name]) == expected


def test_s2_is_separately_pinned_approved_and_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    upload = importlib.import_module("mixture367.upload_pool")
    root, _ = fixture_pool(tmp_path, 36702)
    fake = FakeVolume()
    monkeypatch.setenv("I_APPROVED_PAID_RUN", "yes")
    monkeypatch.delenv("I_APPROVED_S2", raising=False)
    args = ["--pool", str(root), "--arm", "native", "--execute", "--s2"]
    pin = digest((root / "published.json").read_bytes())
    with pytest.raises(PermissionError, match="I_APPROVED_S2"):
        upload.main([*args, "--s2-sha256", pin], uploader=fake)
    monkeypatch.setenv("I_APPROVED_S2", "yes")
    with pytest.raises(SystemExit):
        upload.main(args, uploader=fake)
    with pytest.raises(ValueError, match="pin"):
        upload.main([*args, "--s2-sha256", "0" * 64], uploader=fake)
    assert not fake.files
    upload.main([*args, "--s2-sha256", pin], uploader=fake)
    assert "r0-367-pool-native-s2" in capsys.readouterr().out
    assert "pool/manifest.sha256" in fake.read


def test_brake_refuses_unapproved_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("I_APPROVED_PAID_RUN", raising=False)
    brake = importlib.import_module("modal_brakes.brake_test")
    with pytest.raises(PermissionError, match="I_APPROVED_PAID_RUN"):
        brake.main()


def test_pool_shows_confirmed_upload_and_readback_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    upload = importlib.import_module("mixture367.upload_pool")
    root, pins = fixture_pool(tmp_path)
    for i in range(130):
        (root / f"ready/file-{i}").write_bytes(b"fixture")
    fake = FakeVolume()
    monkeypatch.setenv("I_APPROVED_PAID_RUN", "yes")
    upload.main(["--pool", str(root), "--arm", "native", "--execute"], pins=pins, uploader=fake)
    out, err = capsys.readouterr()
    assert out == "VERIFIED r0-367 r0-367-pool-native 135 files\n"
    assert "Hashing" in err
    uploads = [line for line in err.splitlines() if line.startswith("Upload")]
    assert "64/135" in uploads[1]
    assert "135/135" in uploads[-1]
    assert "100%" in uploads[-1]
    assert "135/135" in err.splitlines()[-1]
    assert err.index("Upload") < err.index("Verify")
    assert "MiB" in err
    assert "\r" not in err
    assert len(fake.read) == 135


def test_failed_batch_never_claims_upload_or_verification_finished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class Interrupted(FakeVolume):
        def upload(self, files: dict[str, Path]) -> None:
            if self.files:
                raise OSError("interrupted upload")
            super().upload(files)

    upload = importlib.import_module("mixture367.upload_pool")
    root, pins = fixture_pool(tmp_path)
    for i in range(65):
        (root / f"ready/file-{i}").write_bytes(b"fixture")
    fake = Interrupted()
    monkeypatch.setenv("I_APPROVED_PAID_RUN", "yes")
    with pytest.raises(OSError, match="interrupted upload"):
        upload.main(["--pool", str(root), "--arm", "native", "--execute"], pins=pins, uploader=fake)
    out, err = capsys.readouterr()
    assert not out
    assert "pool/published.json" not in fake.files
    assert "Verify" not in err
    assert "100%" not in err.split("Upload", 1)[1]
    assert "ETA" in err.split("Upload", 1)[1]


def test_pool_samples_pinned_payloads_and_checks_all_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    upload = importlib.import_module("mixture367.upload_pool")
    root, pins = fixture_pool(tmp_path, count=200)
    args = ["--pool", str(root), "--arm", "native", "--execute"]
    monkeypatch.setenv("I_APPROVED_PAID_RUN", "yes")
    fake = FakeVolume()
    upload.main(args, pins=pins, uploader=fake)
    out, err = capsys.readouterr()
    assert len(fake.files) == 204
    assert len(fake.read) == 104
    assert {
        "pool/manifest.sha256",
        "pool/published.json",
        "pool/selection.jsonl",
        "pool/ready/schedule.json",
    } <= fake.read
    assert "204/204" in err
    assert "104/104" in err.splitlines()[-1]
    assert "VERIFIED" in out
    assert "sampled 100/200 payloads" in out
    replay = FakeVolume()
    upload.main(args, pins=pins, uploader=replay)
    assert replay.read == fake.read


def test_full_readback_catches_corruption_outside_the_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    upload = importlib.import_module("mixture367.upload_pool")
    root, pins = fixture_pool(tmp_path, count=101)
    args = ["--pool", str(root), "--arm", "native", "--execute"]
    monkeypatch.setenv("I_APPROVED_PAID_RUN", "yes")
    fake = FakeVolume()
    upload.main(args, pins=pins, uploader=fake)
    capsys.readouterr()
    (missed,) = fake.files.keys() - fake.read
    with pytest.raises(ValueError, match="download"):
        upload.main([*args, "--verify", "full"], pins=pins, uploader=FakeVolume(missed))
    assert "VERIFIED" not in capsys.readouterr().out
    full = FakeVolume()
    upload.main([*args, "--verify", "full"], pins=pins, uploader=full)
    assert full.read == full.files.keys()
    assert "105 files" in capsys.readouterr().out


def test_corrupt_sampled_payload_refuses_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    upload = importlib.import_module("mixture367.upload_pool")
    root, pins = fixture_pool(tmp_path, count=120)
    args = ["--pool", str(root), "--arm", "native", "--execute"]
    monkeypatch.setenv("I_APPROVED_PAID_RUN", "yes")
    fake = FakeVolume()
    upload.main(args, pins=pins, uploader=fake)
    capsys.readouterr()
    sampled = next(name for name in fake.read if name.endswith(".npz"))
    with pytest.raises(ValueError, match="download"):
        upload.main(args, pins=pins, uploader=FakeVolume(sampled))
    out, err = capsys.readouterr()
    assert "VERIFIED" not in out
    assert "100%" not in err.split("Verify", 1)[1]
