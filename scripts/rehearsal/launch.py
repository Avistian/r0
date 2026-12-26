"""Submit a single capped rehearsal segment without a development scoring loop."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

from graph_supply import (
    checkpoint_store,
    deferred,
    gpu_budget,
    modal_a100,
    modal_cpu,
    on_track,
)

from . import budget, plan, runtime

ENVIRONMENT = modal_cpu.ENVIRONMENT
VOLUME = "r0-rehearsal-rising-3691001-v4" if budget.RISING else "r0-rehearsal-1m-3678001-v1"
PAYLOAD = (
    *modal_a100.PAYLOAD,
    ":(exclude)scripts/graph_supply/dev_worker.py",
    ":(exclude)scripts/graph_supply/dev_panel.py",
    *(
        "scripts/rehearsal/" + s + ".py"
        for s in ("__init__", "runtime", "plan", "budget", "content", "worker", "progress")
    ),
)

if budget.RISING:
    PAYLOAD += (
        *(
            f"scripts/rehearsal/{name}.py"
            for name in ("height", "sizes", "width", "ramp", "rising")
        ),
        *(
            f"scripts/rehearsal/next_run/{name}.py"
            for name in (
                "__init__",
                "clock",
                "curriculum",
                "packing",
                "targets",
                "retain",
                "schedule",
            )
        ),
    )


def return_folders(packet):
    """Production handoffs bind the checkpoint files separately."""
    if budget.main_packet(packet):
        return (packet["job"],)
    return packet["job"], packet["stage"]


def remote(*, seal=None):
    """Only standard library imports until the pinned training archive is verified."""

    def worker(lease, evidence, packet):
        import json
        import os
        import signal
        import subprocess
        import sys
        import tarfile
        import time
        from pathlib import Path

        # This second guard must work before importing anything from the archive.
        main = "campaign" in packet or packet.get("arm") == "pretrain"
        if (
            main != (seal is not None)
            or main
            and (
                packet.get("arm") != "pretrain"
                or packet.get("policy") != "metered-45m-v1"
                or packet.get("campaign", {}).get("total") != 45_000_000
                or hashlib.sha256(
                    json.dumps(packet, sort_keys=True, allow_nan=False).encode()
                ).hexdigest()
                != seal
            )
        ):
            raise ValueError("main training requires the guarded lane")
        if not lease.put("started", True, skip_if_exists=True):
            raise RuntimeError("packet already started, refusing automatic replay")
        start = time.monotonic()
        limit = start + packet["timeout"] - 55
        source = Path("/packet/r0.tar")
        if hashlib.sha256(source.read_bytes()).hexdigest() != packet["source"]:
            raise ValueError("unapproved archive")
        with tarfile.open(source) as tar:
            tar.extractall("/opt/r0", filter="data")
        work = Path("/tmp/rehearse")
        work.mkdir()
        request = work / "request.json"
        packet_path = work / "packet.json"
        packet_path.write_text(json.dumps(dict(packet, stop_at=limit - 35)))
        output = Path("/results")
        job = output / packet["job"]
        if job.exists():
            raise ValueError("existing job destination")
        try:
            with subprocess.Popen(
                [sys.executable, "-BPu", "-m", "rehearsal.worker", str(packet_path)],
                cwd="/opt/r0",
                start_new_session=True,
            ) as child:
                try:
                    while child.poll() is None and time.monotonic() < limit:
                        if request.is_file():
                            item = json.loads(request.read_bytes())
                            request.unlink()
                            evidence.commit()
                            if item["op"] == "commit":
                                result = item["cursor"]
                            else:
                                raise ValueError("unknown request")
                            tmp = work / "reply.tmp"
                            tmp.write_text(json.dumps(result, allow_nan=False))
                            tmp.replace(work / "reply.json")
                        else:
                            time.sleep(0.35)
                finally:
                    if child.poll() is None:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait()
                code = child.returncode
        finally:
            evidence.commit()
        files = {}
        for folder in (job,) if main else (job, output / packet["stage"]):
            if folder.exists():
                for path in folder.rglob("*"):
                    if path.is_file() and not path.name.endswith(".pending"):
                        with path.open("rb") as f:
                            files[path.relative_to(output).as_posix()] = hashlib.file_digest(
                                f, "sha256"
                            ).hexdigest()
        return dict(exit_code=code, seconds=time.monotonic() - start, files=files)

    return worker


def fetch(volume, name, sha, dest):
    if (
        not re.fullmatch(r"[A-Za-z0-9._/-]+", name)
        or Path(name).is_absolute()
        or ".." in Path(name).parts
        or name != Path(name).as_posix()
        or dest.is_symlink()
        or any(parent.is_symlink() for parent in dest.parents)
    ):
        raise ValueError("unsafe filename")
    if dest.exists() and on_track.file_digest(dest) == sha:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as work:
        tmp = Path(work) / "download"
        with tmp.open("xb") as stream:
            for chunk in volume.read_file(name):
                if stream.tell() + len(chunk) > 4 << 30:
                    raise ValueError("unexpected evidence size")
                stream.write(chunk)
        if on_track.file_digest(tmp) != sha:
            raise ValueError("wrong evidence digest")
        tmp.replace(dest)


def read_back(volume, name, sha, dest):
    for attempt in range(4):
        try:
            fetch(volume, name, sha, dest)
            return
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def wait(call, connection_error, deadline):
    while time.monotonic() < deadline:
        try:
            return call.get(timeout=8)
        except TimeoutError as exc:
            if exc.args:
                raise
        except connection_error:
            print("stage=monitor transient_connection_error polling_existing_call", flush=True)
            time.sleep(2)
    raise TimeoutError("result not observed before local deadline")


def parents(root, stage, cursor):
    """Check all decisions locally before spending. Never upload examples or predictions."""
    previous = "ABC"[: "ABC".index(stage)]
    before = previous + (stage if cursor else "")
    deferred.guard(root / stage)
    if not cursor and (root / stage / "latest.json").exists():
        raise ValueError("stage already started")
    hashes = [checkpoint_store.latest(root / s)[1]["sha256"] for s in before]
    approvals = {
        s: deferred.read(root / s, digest)
        for s, digest in zip(before, hashes, strict=True)
        if s != stage
    }
    runtime.predecessors(root, stage, cursor, hashes, approvals=approvals)
    return hashes, approvals


def provider():
    os.environ["MODAL_IMAGE_BUILDER_VERSION"] = "2025.06"
    import modal

    profile = subprocess.check_output(["modal", "profile", "current"], text=True).strip()
    if profile != "pszar92":
        raise ValueError("different Modal profile")
    return modal


def launch(args, work):
    modal = provider()
    revision, digest = modal_cpu.packet(work, args.upstream.resolve(), payload=PAYLOAD)
    stage, cur = args.stage, args.cursor
    series = plan.chain(stage, cur, args.windows, args.cores)
    if (
        stage == "A"
        and cur == 0
        and (args.windows != 1 or budget.maximum(args.cores, args.timeout) >= 2)
    ):
        raise ValueError("begin with a single pilot below $2")
    if not re.fullmatch(r"[a-z][a-z0-9-]{2,36}", args.job):
        raise ValueError("bad job name")
    before, approvals = parents(args.root, stage, cur)
    packet = dict(
        job=args.job,
        revision=revision,
        source=digest,
        stage=stage,
        cursor=cur,
        windows=args.windows,
        tables=series.total,
        cores=args.cores,
        timeout=args.timeout,
        parents=before,
        approvals=approvals,
    )
    if budget.RISING:
        packet.update(arm=budget.ARM, protocol=plan.VERSION, inventory=plan.inventory(stage))
    if not before:
        import torch

        _, windows = plan.create("A", plan.inventory("A"), torch.device("cpu"))
        path = work / "initial.pt"
        weights = runtime.write_initial(windows, path)
        packet["initial_weights"] = weights
        packet["initial"] = on_track.file_digest(path)
    folder = args.root / args.job
    folder.mkdir(exist_ok=False)
    reservation = budget.reserve(args.ledgers, packet)
    return dispatch(
        modal,
        work,
        args.root,
        reservation,
        volume_name=VOLUME + "-offline-v1",
        app_name="r0-1m-rising" if budget.RISING else "r0-1m-rehearsal",
    )


def dispatch(modal, work, root, reservation, *, volume_name, app_name, metered_ledger=None):
    packet = reservation["packet"]
    seal = None
    if metered_ledger is not None:
        from pretrain import funding

        seal = funding.confirm(metered_ledger, reservation)
    elif budget.main_packet(packet):
        raise ValueError("main training requires the guarded lane")
    first = not packet["parents"]
    job = packet["job"]
    folder = root / job
    (folder / "reservation.json").write_text(json.dumps(reservation, indent=2))
    print(
        f"stage=reservation job={job} max_usd={reservation['usd']} "
        f"total_reserved_usd={reservation['reserved_usd']} revision={packet['revision']}",
        flush=True,
    )
    options = dict(reservation["resources"])
    for key in ("cpu", "memory"):
        options[key] = tuple(options[key])
    volume = modal.Volume.from_name(
        volume_name, create_if_missing=first, environment_name=ENVIRONMENT
    )
    app = modal.App(app_name, include_source=False)
    image = modal_cpu.image(
        modal,
        work,
        torch_spec="torch==2.15.0",
        environment=dict(gpu_budget.environment(compile_graphs=True), R0_REHEARSAL_ARM=budget.ARM),
    )
    if first:
        image = image.add_local_file(work / "initial.pt", "/packet/initial.pt")
    runner = app.function(
        name="train",
        image=image,
        volumes={"/results": volume},
        serialized=True,
        include_source=False,
        **options,
    )(remote(seal=seal))
    with (
        modal.enable_output(),
        app.run(environment_name=ENVIRONMENT),
        modal.Dict.ephemeral(environment_name=ENVIRONMENT) as channel,
    ):
        (folder / "app.json").write_text(json.dumps(dict(id=app.app_id)))
        call = runner.spawn(channel, volume, packet)
        (folder / "call.json").write_text(json.dumps(dict(id=call.object_id)))
        result = wait(
            call,
            modal.exception.ConnectionError,
            time.monotonic() + packet["timeout"] + 900,
        )
    result.update(app=app.app_id, call=call.object_id, actual_usd="NOT_MEASURED")
    (folder / "result.json").write_text(json.dumps(result, allow_nan=False, indent=2))
    print(
        f"stage=return exit={result['exit_code']} seconds={result['seconds']:.3f} "
        f"app={result['app']} files={len(result['files'])}",
        flush=True,
    )
    receive(volume, root, packet, result)
    return result["exit_code"]


def receive(volume, root, packet, result):
    stage, cur = packet["stage"], packet["cursor"]
    production = budget.main_packet(packet)
    for name, sha in result["files"].items():
        if Path(name).parts[0] not in return_folders(packet):
            raise ValueError("evidence outside run")
        if production and Path(name).parts[1:] not in {
            ("trace.jsonl.gz",),
            ("events.jsonl.gz",),
            ("metrics.json",),
            ("handoff.json",),
            ("synthetic-tail.npz",),
            ("tail.json",),
            ("stopped.json",),
            ("stopped.pt",),
        }:
            raise ValueError("unexpected production evidence")
        read_back(volume, name, sha, root / name)
    if not result["exit_code"]:
        if production:
            from functools import partial

            from pretrain import handoff

            handoff.receive(root, packet, partial(read_back, volume))
        latest = checkpoint_store.latest(root / stage)[1]
        if latest["cursor"] != cur + packet["tables"]:
            raise ValueError("mismatched final cursor")
        print(
            f"stage=download verified_cursor={latest['cursor']} sha256={latest['sha256']} "
            "development=offline",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=plan.TARGET, required=True)
    parser.add_argument("--cursor", type=int, required=True)
    parser.add_argument("--windows", type=int, required=True)
    parser.add_argument("--cores", type=int, default=64)
    parser.add_argument("--timeout", type=int, required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--ledgers", type=Path, required=True)
    parser.add_argument(
        "--tables", type=Path, help="legacy argument, ignored. Score using offline_review."
    )
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--arm", choices=("control", "rising"), default="control")
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    if args.arm != budget.ARM:
        parser.error("--arm must match R0_REHEARSAL_ARM")
    if not args.submit:
        print("maximum_usd", budget.maximum(args.cores, args.timeout))
        return 0
    with tempfile.TemporaryDirectory() as work:
        return launch(args, Path(work))


if __name__ == "__main__":
    raise SystemExit(main())
