"""Modal boundary used only after explicit operator approval and local validation."""

import hashlib
import importlib
import json
import os
import re
import shlex
import stat
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]


def identify(output, token_id):
    """Refuse ambiguous output or authentication via a different active profile."""
    ids = re.findall(r"^Token: (\S+)\s*$", output, re.MULTILINE)
    users = re.findall(r"^Service User: (\S+) \([^()\n]+\)\s*$", output, re.MULTILINE)
    if ids != [token_id] or len(users) != 1 or re.search("^User:", output, re.MULTILINE):
        raise ValueError("could not verify the active service user")
    return users[0]


def service_user():
    # The CLI displays the token ID. Keep both output streams private, even on failure.
    try:
        result = subprocess.run(
            [sys.executable, "-m", "modal", "token", "info"],
            env=dict(os.environ, NO_COLOR="1", COLUMNS="512"),
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, UnicodeError, subprocess.SubprocessError):
        raise ValueError("service user check unavailable") from None
    if result.returncode:
        raise ValueError("service user check failed")
    return identify(result.stdout, os.environ["MODAL_TOKEN_ID"])


def restore(volume, key, manifest, out):
    """Fetch only the declared run evidence, checking each file before publishing it."""
    for name, expected in manifest.items():
        relative = PurePosixPath(name)
        if (
            not relative.parts
            or relative.is_absolute()
            or ".." in relative.parts
            or "\\" in name
            or str(relative) != name
            or not (out / name).resolve().is_relative_to(out.resolve())
        ):
            raise ValueError("unsafe evidence path")
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        with tempfile.NamedTemporaryFile(dir=target.parent) as stream:
            for chunk in volume.read_file(f"{key}/{name}"):
                stream.write(chunk)
                digest.update(chunk)
            if digest.hexdigest() != expected:
                raise ValueError("evidence digest mismatch")
            stream.flush()
            os.link(stream.name, target)


def _image(modal, archive):
    # Use the CUDA PyTorch distribution. The repo's uv lock deliberately selects CPU.
    return (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("libgomp1")
        .uv_pip_install(
            "numpy==2.5.5",
            "torch==2.15.0",
            "scipy==1.18.1",
            "scikit-learn==1.9.1",
            "xgboost-cpu==3.4.1",
            "lightgbm==4.7.0",
            "pandas==3.1.1",
            "pyarrow==26.0.1",
        )
        .env(
            {
                "PYTHONPATH": "/opt/r0/src:/opt/r0/scripts",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "WANDB_MODE": "disabled",
                "TRITON_DEFAULT_FP_FUSION": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
        )
        .add_local_file(archive, remote_path="/tmp/r0-source.tar", copy=True)
        .run_commands("mkdir -p /opt/r0 && tar -xf /tmp/r0-source.tar -C /opt/r0")
        .workdir("/opt/r0")
    )


def run_stages(lines, benchmark_deadline):
    """Stop a slow compute sweep before it consumes the pilot budget."""
    *benchmarks, training = lines
    if len(benchmarks) != int(benchmark_deadline is not None):
        raise ValueError("unexpected benchmark plan")
    if benchmarks:
        remaining = benchmark_deadline - time.monotonic()
        print(f"stage=benchmark start remaining_seconds={remaining:.2f}", flush=True)
        try:
            if remaining <= 0:
                raise subprocess.TimeoutExpired(benchmarks[0], 0)
            subprocess.run(shlex.split(benchmarks[0]), check=True, timeout=remaining)
        except subprocess.TimeoutExpired:
            print("stage=benchmark timeout", flush=True)
        else:
            print("stage=benchmark complete", flush=True)
    print("stage=training start", flush=True)
    subprocess.run(shlex.split(training), check=True)
    # A planned pause also exits successfully. A measurement can cover one segment.
    if Path("run/measurement.json").is_file():
        print("stage=training measurement_saved", flush=True)
    elif Path("run/checkpoint.pt").is_file():
        print("stage=training checkpoint_only", flush=True)
    else:
        print("stage=training process_exited", flush=True)


def wait_for_result(call, connection_error, deadline):
    """Poll one existing call. A transport failure never submits another input."""
    delay = 1
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"Result wait expired for {call.object_id}. Worker status unknown.")
        try:
            return call.get(timeout=min(15, remaining))
        except TimeoutError as error:
            # FunctionCall.get raises an empty built-in TimeoutError while pending.
            # Preserve errors from the worker and Modal's distinct FunctionTimeoutError.
            if error.args:
                raise
            delay = 1
        except connection_error:
            print(
                f"stage=result connection_lost call_id={call.object_id} retry_read_seconds={delay}",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(min(delay, max(0, deadline - time.monotonic())))
            delay = min(15, delay * 2)


def _stage_source(plan, scratch):
    """Make an immutable upload from the approved revision before reserving."""
    archive = scratch / "source.tar"
    source = [
        "src/r0",
        "scripts/bench_a100_mfu.py",
        "scripts/mixture367/probe_provider.py",
        "scripts/mixture367/pilot.py",
        "scripts/mixture367/pilot_metrics.py",
        "scripts/mixture367/pilot_context.py",
    ]
    if plan["app"] == "r0-367-tabicl-probe":
        source = [
            "src/r0",
            "scripts/mixture367",
            "docs/verification/issue367/assembly/supply/pins.json",
        ]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if plan.get("revision", revision) != revision:
        raise ValueError("source changed after preflight")
    subprocess.run(
        ["git", "archive", f"--output={archive}", revision, *source], cwd=ROOT, check=True
    )
    return revision


def _seal_source(scratch):
    """Keep the original Git archive stable through data verification and image creation."""
    source = scratch / "source.tar"
    source.chmod(0o400)

    def fingerprint():
        info = source.lstat()
        if (
            not stat.S_ISREG(info.st_mode)
            or stat.S_IMODE(info.st_mode) != 0o400
            or info.st_nlink != 1
            or info.st_uid != os.geteuid()
            or info.st_size == 0
        ):
            raise ValueError("unprotected source archive")
        with source.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").digest()
        return info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns, info.st_mtime_ns, digest

    initial = fingerprint()

    def verify():
        if fingerprint() != initial:
            raise ValueError("source archive changed during staging")
        # Reject a source newer than a fresh file on the same filesystem. Never backdate it.
        with tempfile.TemporaryFile(dir=scratch) as clock:
            if source.stat().st_mtime_ns > os.fstat(clock.fileno()).st_mtime_ns:
                raise ValueError("source archive timestamp is ahead of the filesystem clock")

    return verify


def interruption(folder):
    try:
        rows = (folder / "metrics.jsonl").read_bytes().splitlines()
        step = json.loads(rows[-1])["step"]
    except (OSError, ValueError, TypeError, IndexError, KeyError):
        return InterruptedError("training incomplete, verify the retained checkpoint and metrics")
    if type(step) is int and step == 0:
        return InterruptedError(
            "retained a step-zero checkpoint. Verify the initial state before a new reservation "
            "with the original --pool, seed and revision in a fresh continuation directory"
        )
    if type(step) is int and step > 0:
        return InterruptedError("training incomplete, retained the checkpoint for --continue-from")
    return InterruptedError("training incomplete, verify the retained checkpoint step")


def submit(plan, audit, out, *, typed_archive=None, reserve=None, link_readonly=False):
    """Execute one approved plan, with no automatic retries or extra GPU workers."""
    if ("typed_archive_sha256" in plan) != (typed_archive is not None) or (
        link_readonly and typed_archive is None
    ):
        raise ValueError("unexpected synthetic archive")
    if typed_archive is not None and reserve is None:
        raise ValueError("the typed archive requires a reservation after staging")
    with tempfile.TemporaryDirectory() as temp, ExitStack() as lease:
        scratch = Path(temp)
        local = None
        verify_lease = None
        # Let the source settle while the large, read-only context bank is verified.
        early = link_readonly and "context_parent" in plan
        if early:
            revision = _stage_source(plan, scratch)
            verify_source = _seal_source(scratch)
        if typed_archive is not None:
            from . import typed_remote

            if link_readonly:
                local, verify_lease = lease.enter_context(
                    typed_remote.linked_upload(typed_archive, scratch, plan)
                )
            else:
                local = typed_remote.prepare_upload(typed_archive, scratch, plan)
        if early:
            verify_source()
        else:
            revision = _stage_source(plan, scratch)
        if verify_lease is not None:
            verify_lease()
        if reserve is not None:
            reserve()
        if early:
            verify_source()

        def finish_upload():
            if early:
                verify_source()
            lease.close()

        _submit(
            dict(plan, revision=revision),
            audit,
            out,
            scratch=scratch,
            typed_archive=local,
            **({"finish_upload": finish_upload} if link_readonly else {}),
        )


def _submit(plan, audit, out, *, scratch, typed_archive, finish_upload=None):
    modal = importlib.import_module("modal")
    environment = plan["environment"]
    mounts = {}
    for name, mount in plan["read_only"].items():
        volume = modal.Volume.from_name(name, environment_name=environment)
        if mount == "/mnt/input" or mount.startswith("/mnt/s1/"):
            expected = (
                plan["publication"]
                if mount == "/mnt/input"
                else plan["publications"][mount.split("/")[-1]]
            )
            digest = hashlib.sha256()
            for chunk in volume.read_file("pool/published.json"):
                digest.update(chunk)
            if digest.hexdigest() != expected:
                raise ValueError("remote publication digest mismatch")
        elif not any(volume.read_file("manifest.sha256")):
            raise ValueError("missing panel manifest")
        mounts[mount] = volume.with_mount_options(read_only=True)

    evidence = modal.Volume.from_name(
        plan["evidence_volume"], environment_name=environment, create_if_missing=True, version=2
    )
    mounts["/evidence"] = evidence
    app = modal.App(plan["app"], include_source=False)
    transformer_probe = plan["app"] == "r0-367-tabicl-probe"

    def worker(key, lines, report, benchmark_timeout):
        import hashlib
        import shutil
        import subprocess
        import time
        from pathlib import Path

        started = time.monotonic()
        deadline = started + benchmark_timeout if benchmark_timeout is not None else None
        print("stage=setup checking GPU", flush=True)
        import torch
        from mixture367.probe_provider import run_stages

        if (
            "A100" not in torch.cuda.get_device_name()
            or torch.cuda.get_device_properties(0).total_memory < 75 * 2**30
            or not torch.cuda.is_bf16_supported()
        ):
            raise ValueError("requires A100 80 GB and BF16")
        print("stage=setup preparing evidence", flush=True)
        destination = Path("/evidence") / key
        if transformer_probe and destination.exists():
            from mixture367.reference_resume import retained

            return retained(destination, report)
        destination.mkdir()
        Path("audit.json").write_bytes(report)
        try:
            run_stages(lines, deadline)
        except subprocess.CalledProcessError:
            if transformer_probe and Path("run").is_dir():
                from mixture367.training_attempt import recover

                recover(Path("run"))
            if not transformer_probe or not Path("run/checkpoint.pt").is_file():
                raise
            print("stage=training interrupted retaining checkpoint", flush=True)
        finally:
            print("stage=evidence saving", flush=True)
            # Pilot uses file locks and atomic checkpoint writes on the container disk.
            if Path("run").is_dir():
                shutil.copytree("run", destination, dirs_exist_ok=True)
            for name in ("audit.json", "mfu.jsonl"):
                if Path(name).is_file():
                    shutil.copyfile(name, destination / name)
            evidence.commit()
            print("stage=evidence committed", flush=True)
        result = {}
        for file in destination.rglob("*"):
            if file.is_file():
                with file.open("rb") as stream:
                    result[file.relative_to(destination).as_posix()] = hashlib.file_digest(
                        stream, "sha256"
                    ).hexdigest()
        if "measurement.json" not in result:
            if transformer_probe:
                from mixture367.reference_resume import retained

                return retained(destination, report)
            raise ValueError("incomplete measurement")
        return result

    key = plan["evidence_key"]
    revision = plan["revision"]
    image = _image(modal, scratch / "source.tar")
    if typed_archive is not None:
        from . import typed_remote

        image = image.add_local_file(typed_archive, remote_path=typed_remote.REMOTE)
    run = app.function(
        name="train",
        image=image,
        serialized=True,
        include_source=False,
        volumes=mounts,
        cpu=(plan["cores"], plan["cores"]),
        memory=(plan["memory_mib"], plan["memory_mib"]),
        timeout=plan["timeout"],
        startup_timeout=plan["startup_timeout"],
        gpu=plan["gpu"],
        retries=0,
        min_containers=0,
        max_containers=1,
        buffer_containers=0,
        scaledown_window=plan["scaledown_window"],
        single_use_containers=True,
        block_network=True,
    )(worker)
    # These probes have a hard deadline and can be collected by call ID after a disconnect.
    detached = transformer_probe and ("segment" in plan or "context_parent" in plan)
    with modal.enable_output(), app.run(environment_name=environment, detach=detached):
        (out / "app.json").write_text(json.dumps(dict(app_id=app.app_id, revision=revision)))
        # At this point the mount is uploaded. Reject a broken lease before starting a GPU.
        if finish_upload is not None:
            try:
                finish_upload()
            except (OSError, ValueError):
                if plan.get("linked_readonly_archive"):
                    from . import reference_reservation

                    reference_reservation.record_lease_refusal(out, plan, app.app_id)
                raise
        call = run.spawn(key, plan["commands"], audit, plan["benchmark_timeout"])
        (out / "call.json").write_text(json.dumps(dict(call_id=call.object_id)))
        if typed_archive is not None and finish_upload is None:
            # The mount has been uploaded and the call can be recovered by ID.
            # Only remove the private upload path, never the pinned input.
            try:
                typed_archive.unlink()
            except OSError:
                # The temporary directory will retry cleanup after collecting the result.
                print("stage=upload cleanup=deferred", file=sys.stderr, flush=True)
        print(f"stage=result waiting call_id={call.object_id}", flush=True)
        # Bound client waiting without changing the worker lease or spend reservation.
        deadline = time.monotonic() + plan["startup_timeout"] + plan["timeout"] + 60
        manifest = wait_for_result(call, modal.exception.ConnectionError, deadline)
    incomplete = transformer_probe and "measurement.json" not in manifest
    target = out / "interrupted" if incomplete else out
    if incomplete:
        target.mkdir()
    (target / "manifest.json").write_text(json.dumps(manifest, sort_keys=True))
    restore(evidence, key, manifest, target)
    if incomplete:
        raise interruption(target)
