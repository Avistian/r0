"""Bounded one-container CPU adapter. Execution is explicit, never part of tests."""

import argparse
import fcntl
import gzip
import hashlib
import json
import os
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from mixture366.upstream import ARCHIVE

ROOT = Path(__file__).resolve().parents[2]
LEDGER = "graph-supply-cpu-reservations.jsonl"
MAXIMUM = Decimal("250")
ENVIRONMENT = "r0-367"
PAYLOAD = (
    "src/r0",
    "scripts/graph_supply",
    "scripts/mixture366/upstream.py",
    "scripts/mixture366/measure.py",
    "scripts/mixture366/response.py",
    "scripts/mixture367/context_screen.py",
    "scripts/mixture367/coverage_policy.py",
    "scripts/mixture367/pilot_response.py",
    "scripts/mixture367/training_windows.py",
)
WHEEL = (
    "https://download-r2.pytorch.org/whl/cpu/"
    "torch-2.15.0%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl"
    "#sha256=0955c7e3446326293f48af18fad67872fa31dee5a36a87690eb9e5be8b465be3"
)


def resources(phase):
    durations = {"profile": 780, "delivery": 780, "sprint": 430, "pace": 380}
    if phase not in durations:
        raise ValueError("unrecognized CPU phase")
    return dict(
        cpu=(64, 64),
        memory=(131072, 131072),
        max_containers=1,
        min_containers=0,
        buffer_containers=0,
        retries=0,
        timeout=durations[phase],
        startup_timeout=180,
        scaledown_window=2,
        single_use_containers=True,
        block_network=True,
    )


def maximum_usd(phase):
    opts = resources(phase)
    seconds = opts["timeout"] + opts["startup_timeout"] + opts["scaledown_window"] + 60
    rate = Decimal("0.0000131") * opts["cpu"][1] + Decimal("0.00000222") * (
        opts["memory"][1] // 1024
    )
    return rate * seconds + Decimal("0.14")


def reserve(prior, phase, revision, digest):
    """Charge the full envelope even on interruption. Never mutate the training ledger."""
    cost = maximum_usd(phase)
    if prior.name == LEDGER:
        raise ValueError("use the pre-existing training reservation ledger")
    cpu = prior.resolve().with_name(LEDGER)
    with prior.open("r") as base, cpu.open("a+") as stream:
        fcntl.flock(base, fcntl.LOCK_SH)
        fcntl.flock(stream, fcntl.LOCK_EX)
        entries = [json.loads(line) for line in base]
        if not entries or entries[-1]["cumulative_limit_usd"] != int(MAXIMUM):
            raise ValueError("unrecognized prior cap")
        previous = Decimal(entries[-1]["reserved_total_usd"])
        stream.seek(0)
        used = Decimal(0)
        for line in stream:
            record = json.loads(line)
            if Decimal(record["usd"]) != maximum_usd(record["phase"]):
                raise ValueError("unrecognized prior CPU reservation")
            used += Decimal(record["usd"])
        total = previous + used + cost
        if not previous.is_finite() or previous < 0 or total > MAXIMUM:
            raise ValueError("gross reservation cap exceeded")
        record = dict(
            utc=datetime.now(UTC).isoformat(),
            phase=phase,
            revision=revision,
            payload_sha256=digest,
            prior_usd=str(previous),
            usd=str(cost),
            gross_usd=str(total),
            resources=resources(phase),
        )
        stream.write(json.dumps(record, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
        return record


def packet(work, upstream):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if git("status", "--porcelain", "--", *PAYLOAD):
        raise ValueError("commit the exact source before building the CPU packet")
    revision = git("rev-parse", "HEAD")
    source = work / "r0.tar"
    git("archive", "--output", str(source), revision, *PAYLOAD)
    tar = work / "upstream.tar.gz"
    archived = upstream.with_name("upstream.tar.gz").read_bytes()
    if hashlib.sha256(archived).hexdigest() != ARCHIVE:
        raise ValueError("unrecognized prior")
    tar.write_bytes(archived)
    for path in (source, tar):
        path.chmod(0o400)
    return revision, hashlib.sha256(source.read_bytes()).hexdigest()


def image(modal, work):
    return (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("gcc", "libc6-dev", "libgomp1")
        .uv_pip_install(
            f"torch @ {WHEEL}",
            "numpy==2.5.5",
            "scipy==1.18.1",
            "scikit-learn==1.9.1",
            "xgboost-cpu==3.4.1",
            "psutil==7.2.2",
            "pandas==3.1.1",
            "pyarrow==26.0.1",
            "lightgbm==4.7.0",
            "tqdm==4.70.1",
        )
        .env(
            dict(
                PYTHONHASHSEED="0",
                PYTHONDONTWRITEBYTECODE="1",
                CUDA_VISIBLE_DEVICES="",
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                NUMEXPR_NUM_THREADS="1",
                VECLIB_MAXIMUM_THREADS="1",
                PYTHONPATH="/opt/r0/src:/opt/r0/scripts:/opt/r0/scripts/mixture366",
            )
        )
        .add_local_file(work / "r0.tar", "/packet/r0.tar")
        .add_local_file(work / "upstream.tar.gz", "/packet/upstream.tar.gz")
    )


def _writer():
    # Carry the writer in the serialized worker, before the packet is extracted.
    def store_report(lease, data):
        import gzip

        payload = gzip.compress(data, compresslevel=2, mtime=0)
        size = 512 * 1024
        for i in range(0, len(payload), size):
            lease.update({i // size: payload[i : i + size]})
        return (len(payload) + size - 1) // size

    return store_report


store_report = _writer()


def load_report(lease, parts, checksum):
    import zlib

    if type(parts) is not int or not 1 <= parts <= 130:
        raise ValueError("invalid evidence length")
    chunks = [lease.get(i) for i in range(parts)]
    if not all(type(c) is bytes and 0 < len(c) <= 512 * 1024 for c in chunks):
        raise ValueError("missing evidence chunk")
    try:
        data = gzip.decompress(b"".join(chunks))
    except (OSError, EOFError, zlib.error) as error:
        raise ValueError("corrupt evidence chunk") from error
    if hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError("evidence checksum mismatch")
    return data


def remote_body():
    store = store_report

    def worker(lease, plan):
        import hashlib
        import os
        import signal
        import subprocess
        import sys
        import tarfile
        import time
        from pathlib import Path

        if not lease.put("started", True, skip_if_exists=True):
            raise RuntimeError("CPU packet already started")
        start = time.monotonic()
        root = Path("/opt/r0")
        source = Path("/packet/r0.tar")
        if hashlib.sha256(source.read_bytes()).hexdigest() != plan["payload_sha256"]:
            raise ValueError("changed CPU source archive")
        with tarfile.open(source) as tar:
            tar.extractall(root, filter="data")
        report = Path("/tmp/measurements.jsonl")
        with subprocess.Popen(
            [sys.executable, "-BPu", "-m", "graph_supply.worker", plan["phase"], str(report)],
            cwd=root,
            start_new_session=True,
        ) as child:
            try:
                code = child.wait(timeout=plan["resources"]["timeout"] - 35)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
                code = 124
        if report.exists() and report.stat().st_size > 64 << 20:
            raise ValueError("oversized CPU report")
        data = report.read_bytes() if report.exists() else b""
        print(f"stage=return exit={code} bytes={len(data)}", flush=True)
        # A large FunctionCall result triggers an external object-store upload.
        # Dict updates use the existing Modal RPC channel with egress disabled.
        parts = store(lease, data)
        return code, time.monotonic() - start, hashlib.sha256(data).hexdigest(), parts

    return worker


def submit(args):
    os.environ["MODAL_IMAGE_BUILDER_VERSION"] = "2025.06"
    import modal
    from mixture367.probe_provider import wait_for_result

    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        revision, digest = packet(work, args.upstream.resolve())
        args.out.mkdir(parents=True, exist_ok=False)
        plan = reserve(args.prior_ledger, args.phase, revision, digest)
        (args.out / "reservation.json").write_text(json.dumps(plan, indent=2) + "\n")
        print(
            f"reserved_usd={plan['usd']} gross_usd={plan['gross_usd']} revision={revision}",
            flush=True,
        )
        app = modal.App("r0-graph-supply-cpu", include_source=False)
        runner = app.function(
            name="supply",
            image=image(modal, work),
            serialized=True,
            include_source=False,
            **plan["resources"],
        )(remote_body())
        with (
            modal.enable_output(),
            app.run(environment_name=ENVIRONMENT),
            modal.Dict.ephemeral(environment_name=ENVIRONMENT) as lease,
        ):
            (args.out / "app.json").write_text(json.dumps(dict(id=app.app_id)))
            call = runner.spawn(lease, plan)
            (args.out / "call.json").write_text(json.dumps(dict(id=call.object_id)))
            deadline = time.monotonic() + plan["resources"]["timeout"] + 900
            code, elapsed, checksum, parts = wait_for_result(
                call, modal.exception.ConnectionError, deadline
            )
            data = load_report(lease, parts, checksum)
        (args.out / "measurements.jsonl").write_bytes(data)
        receipt = dict(
            app=app.app_id,
            call=call.object_id,
            phase=args.phase,
            revision=revision,
            seconds=elapsed,
            sha256=checksum,
            exit_code=code,
            actual_usd="NOT_MEASURED",
        )
        (args.out / "result.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt), flush=True)
        return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-ledger", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", choices=("profile", "delivery", "sprint", "pace"), required=True)
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    if not args.submit:
        print(json.dumps(dict(resources=resources(args.phase), usd=str(maximum_usd(args.phase)))))
        return 0
    return submit(args)


if __name__ == "__main__":
    raise SystemExit(main())
