"""Explicit user execution boundary. Importing this module never imports Modal."""

import importlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

from modal_a100_qualification.plan import (
    RUNTIME_POLICY,
    digest,
    validate_documents,
    validate_public,
)
from modal_a100_qualification.source_archive import verify_archive
from modal_a100_qualification.supervision import write_json

PACKAGES = tuple(RUNTIME_POLICY["packages"])


def load_packet(path: Path) -> dict[str, Any]:
    packet = {
        key: json.loads((path / filename).read_text())
        for key, filename in (
            ("plan", "plan.json"),
            ("run", "run.json"),
            ("resources", "resources.json"),
            ("prices", "pricing.json"),
        )
    }
    plan = packet["plan"]
    expected = validate_documents(packet["run"], packet["resources"], packet["prices"])
    validate_public(packet["run"])
    if any(plan.get(key) != value for key, value in expected.items()):
        raise ValueError("frozen packet documents changed")
    if plan["protocol_sha256"] != digest(
        {key: value for key, value in plan.items() if key != "protocol_sha256"}
    ):
        raise ValueError("frozen plan identity changed")
    source = path / "source"
    launcher_root = Path(__file__).resolve().parents[2]
    launcher_revision = subprocess.check_output(
        ["git", "-C", str(launcher_root), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    launcher_dirty = subprocess.check_output(
        [
            "git",
            "-C",
            str(launcher_root),
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--",
            "src",
            "scripts",
            "pyproject.toml",
            "uv.lock",
        ],
        text=True,
    )
    if launcher_revision != plan["source_revision"] or launcher_dirty:
        raise ValueError("launcher source revision or runtime differs from frozen packet")
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != plan["source_revision"] or subprocess.check_output(
        ["git", "-C", str(source), "status", "--porcelain"],
        text=True,
    ):
        raise ValueError("frozen source changed")
    verify_archive(path / "source.tar", plan.get("source_archive"))
    return packet


def launch(
    packet_path: Path, out: Path, *, volume_name: str, execute_paid_run: bool, provider: Any = None
) -> dict[str, Any]:
    if not execute_paid_run:
        raise ValueError(
            "launch requires explicit --execute-paid-run; offline preparation allocates nothing"
        )
    packet = load_packet(packet_path)
    if (
        not volume_name
        or len(volume_name) > 64
        or any(
            c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
            for c in volume_name
        )
    ):
        raise ValueError("supply a simple explicit Modal Volume name")
    out.mkdir(parents=True, exist_ok=False)
    claim = {
        "status": "SUBMITTING",
        "plan": packet["plan"],
        "volume": volume_name,
        "actual_billed_cost": "NOT_MEASURED",
        "image_packages": PACKAGES,
        "scope": "User invocation only; function retries disabled; no automatic resubmission",
    }
    # Persist before SDK/image operations. Even a lost acknowledgement cannot silently resubmit.
    with (packet_path / "launch-claim.json").open("x") as handle:
        handle.write(
            json.dumps({"out": str(out.resolve()), "protocol": packet["plan"]["protocol_sha256"]})
            + "\n"
        )
        handle.flush()
        os.fsync(handle.fileno())
    directory = os.open(packet_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    write_json(out / "submission.json", claim)
    started = time.monotonic()
    try:
        modal: Any = importlib.import_module("modal") if provider is None else provider
        app = modal.App("r0-a100-production-qualification", include_source=False)
        volume = modal.Volume.from_name(volume_name, create_if_missing=True, version=2)
        image = (
            modal.Image.debian_slim(python_version=RUNTIME_POLICY["python"])
            .apt_install(*RUNTIME_POLICY["system_packages"])
            .uv_pip_install(*PACKAGES)
            .env(
                {
                    "PYTHONPATH": "/opt/r0/src:/opt/r0/scripts",
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "HF_HUB_OFFLINE": "1",
                    "WANDB_MODE": "disabled",
                }
            )
            .add_local_file(
                packet_path / "source.tar",
                remote_path="/opt/r0-source.tar",
                copy=True,
            )
            .run_commands(
                "mkdir -p /opt/r0",
                "printf '%s  /opt/r0-source.tar\\n' "
                + verify_archive(packet_path / "source.tar", packet["plan"]["source_archive"])
                + " | sha256sum --check --strict -",
                "tar --extract --file=/opt/r0-source.tar --directory=/opt/r0 "
                "--same-permissions --no-same-owner",
                "rm /opt/r0-source.tar",
            )
            .workdir("/opt/r0")
        )
        resources = packet["resources"]
        common = dict(
            image=image,
            serialized=True,
            include_source=False,
            volumes={"/evidence": volume},
            cpu=(resources["cpu_cores"], resources["cpu_cores"]),
            memory=(resources["memory_mib"], resources["memory_mib"]),
            ephemeral_disk=resources["ephemeral_disk_mib"],
            startup_timeout=resources["startup_seconds"],
            retries=0,
            min_containers=0,
            max_containers=1,
            buffer_containers=0,
            scaledown_window=2,
            single_use_containers=True,
        )

        def execute(document: dict[str, Any], phase: str) -> dict[str, Any]:
            from pathlib import Path

            from modal_a100_qualification.runtime import execute_phase

            volume.reload()
            return execute_phase(
                document,
                phase,
                source=Path("/opt/r0"),
                volume=Path("/evidence"),
                commit=volume.commit,
            )

        prepare = app.function(
            name="prepare",
            gpu=None,
            timeout=resources["cpu_seconds"] + resources["artifact_sync_seconds"],
            **common,
        )(execute)
        qualify = app.function(
            name="qualify",
            gpu="A100-80GB",
            timeout=resources["gpu_seconds"] + resources["artifact_sync_seconds"],
            **common,
        )(execute)
        with modal.enable_output(), app.run():
            claim.update(app_id=app.app_id, image_id=image.object_id)
            write_json(out / "submission.json", claim)
            claim["cpu"] = prepare.remote(packet, "cpu")
            write_json(out / "submission.json", claim)
            if (
                claim["cpu"]["status"] != "PREPARED"
                or claim["cpu"]["artifact_status"] != "VERIFIED"
            ):
                raise RuntimeError("CPU preparation failed; A100 was not requested")
            if packet["plan"]["execution_scope"] == "CPU_PREPARATION_ONLY":
                claim.update(status="COMPLETED", qualification_status="CPU_PREPARATION_ONLY")
                claim["gpu"] = {"status": "NOT_REQUESTED", "reason": "Frozen CPU-only scope"}
            else:
                audit = claim["cpu"]["cpu_audit_sha256"]
                if (
                    not isinstance(audit, str)
                    or len(audit) != 64
                    or any(c not in "0123456789abcdef" for c in audit)
                ):
                    raise ValueError("invalid CPU audit digest")
                claim["gpu"] = qualify.remote({**packet, "cpu_audit_sha256": audit}, "gpu")
                claim["qualification_status"] = (
                    claim["gpu"].get("qualification", {}).get("status", "NOT_MEASURED")
                )
                claim["status"] = (
                    "FAILED"
                    if claim["gpu"]["status"] != "COMPLETED"
                    else "INCOMPLETE"
                    if (
                        claim["qualification_status"] == "INSUFFICIENT_EVIDENCE"
                        or claim["gpu"].get("qualification", {}).get("evidence_status")
                        == "INSUFFICIENT_EVIDENCE"
                    )
                    else "COMPLETED"
                )
    except BaseException as error:
        claim.update(status="FAILED_OR_UNCERTAIN", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        claim["local_wall_seconds_including_build_queue_and_calls"] = time.monotonic() - started
        claim["provider_billing_reconciliation"] = (
            "PENDING; local wall time is not a provider invoice"
        )
        write_json(out / "submission.json", claim)
    return claim
