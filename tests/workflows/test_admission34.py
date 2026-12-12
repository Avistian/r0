import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

FIXTURE = Path("docs/verification/issue34")


def check(out: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "scripts/admission34.py",
            str(out.parent if (out.parent / "packet.json").exists() else FIXTURE),
            "--history",
            str(out),
            "--pin",
            hashlib.sha256((FIXTURE / "receipt.json").read_bytes()).hexdigest(),
            "--candidate",
            "control",
            "--attempt",
            "1",
            *args,
        ],
        capture_output=True,
        text=True,
    )


def test_one_claim_only(tmp_path: Path) -> None:
    assert "kill switch" in check(tmp_path).stderr
    first = check(tmp_path, "--enabled")
    assert first.returncode == 0, first.stderr
    assert "duplicate" in check(tmp_path, "--enabled").stderr


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("ceiling_cents", 6, "ceiling"),
        ("stop_rule", "PENDING", "identity"),
        ("environment", "UNKNOWN", "identity"),
        ("seeds", {}, "seed"),
        ("looks", [], "looks"),
        ("max_steps", False, "limit"),
        ("classification", "confirmatory", "scientific"),
        ("protocol_sha256", "b" * 64, "protocol"),
    ],
)
def test_bad_proposal_even_with_matching_hashes(
    tmp_path: Path, field: str, value: object, reason: str
) -> None:
    packet = json.loads((FIXTURE / "packet.json").read_bytes())
    packet[field] = value
    receipt = json.loads((FIXTURE / "receipt.json").read_bytes())
    pin = write_request(tmp_path, packet, receipt)
    result = check(tmp_path / "claims", "--enabled", "--pin", pin)
    assert result.returncode != 0
    assert reason in result.stderr


def write_request(root: Path, packet: dict[str, object], receipt: dict[str, object]) -> str:
    data = json.dumps(packet).encode()
    (root / "packet.json").write_bytes(data)
    receipt["packet_sha256"] = hashlib.sha256(data).hexdigest()
    raw = json.dumps(receipt).encode()
    (root / "receipt.json").write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def test_retry_needs_terminal_evidence_and_budget(tmp_path: Path) -> None:
    assert check(tmp_path, "--enabled").returncode == 0
    assert "failure receipt" in check(tmp_path, "--enabled", "--attempt", "2").stderr
    assert "exhausted" in check(tmp_path, "--enabled", "--attempt", "3").stderr
    assert check(tmp_path, "--enabled", "--candidate", "extra").returncode == 0


@pytest.mark.parametrize(
    "key", ["functional", "source_fidelity", "protocol_freeze", "distribution_audit", "spend"]
)
def test_no_receipt_means_no_execution(tmp_path: Path, key: str) -> None:
    packet = json.loads((FIXTURE / "packet.json").read_bytes())
    receipt = json.loads((FIXTURE / "receipt.json").read_bytes())
    del receipt["checks"][key]
    pin = write_request(tmp_path, packet, receipt)
    assert key in check(tmp_path / "claims", "--enabled", "--pin", pin).stderr


def test_failed_attempt_reservation_cannot_be_spent_twice(tmp_path: Path) -> None:
    history = tmp_path / "claims"
    assert check(history, "--enabled").returncode == 0
    assert check(history, "--enabled", "--candidate", "extra").returncode == 0
    receipt = json.loads((FIXTURE / "receipt.json").read_bytes())
    receipt["failure"] = dict(
        status="FAILED_INFRASTRUCTURE",
        reference="fixture-failure",
        claim_sha256=hashlib.sha256((history / "control-1.json").read_bytes()).hexdigest(),
    )
    (tmp_path / "packet.json").write_bytes((FIXTURE / "packet.json").read_bytes())
    data = json.dumps(receipt).encode()
    (tmp_path / "receipt.json").write_bytes(data)
    result = check(
        history, "--enabled", "--attempt", "2", "--pin", hashlib.sha256(data).hexdigest()
    )
    assert "over ceiling" in result.stderr


def test_guarded_entry_cannot_use_an_offline_receipt(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    config.write_text("[training]\nmax_steps=2\nmax_wall_minutes=2\n")
    result = subprocess.run(
        [sys.executable, "scripts/check_compute_caps.py", str(config)],
        env={},
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "kill switch" in result.stderr


def test_guarded_path_checks_binding_and_rejects_reuse(tmp_path: Path) -> None:
    code = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    config = tmp_path / "job.toml"
    config.write_text("[training]\nmax_steps=2\nmax_wall_minutes=2\n")
    packet = json.loads((FIXTURE / "packet.json").read_bytes())
    packet["code"] = code
    receipt = json.loads((FIXTURE / "receipt.json").read_bytes())
    receipt.update(
        approval="guarded",
        execution=dict(
            code=code,
            config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
            run="control-1",
            max_steps=2,
            max_wall_minutes=2,
            gpu="none",
        ),
    )
    history = tmp_path / "claims"
    history.mkdir()
    env = dict(
        COMPUTE_ENABLED="true",
        MAX_TRAIN_RUNS_PER_DAY="2",
        R0_RUN="control-1",
        R0_RESERVATIONS=str(history),
        R0_ADMISSION=str(tmp_path),
        R0_CANDIDATE="control",
        R0_ATTEMPT="1",
        R0_RECEIPT_SHA256=write_request(tmp_path, packet, receipt),
    )

    def request() -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "scripts/check_compute_caps.py", str(config)],
            env=env,
            capture_output=True,
            text=True,
        )

    env["R0_RUN"] = "other"
    assert "unapproved" in request().stderr
    env["R0_RUN"] = "control-1"
    result = request()
    assert result.returncode == 0, result.stderr
    assert "duplicate" in request().stderr
