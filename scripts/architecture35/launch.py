"""Dry by default. Book one authorized, single-use A100 container for the frozen #35 screen."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

from . import budget, continuation, frozen, monitors, stage, train

ROOT = Path(__file__).resolve().parents[2]
ENVIRONMENT = "r0-367"
PAYLOAD = (
    "src/r0/__init__.py",
    "src/r0/modules/__init__.py",
    "src/r0/modules/episodes",
    "src/r0/modules/model",
    "scripts/graph_supply/__init__.py",
    "scripts/graph_supply/demand.py",
    "scripts/graph_supply/fixed_probe.py",
    "scripts/graph_supply/learner.py",
    "scripts/graph_supply/step_training.py",
    "scripts/mixture367/tabicl_specialists.py",
    "scripts/mixture367/tabicl_initialization.py",
    "scripts/mixture367/tabicl_optimization.py",
    *(
        f"scripts/architecture35/{file}.py"
        for file in (
            "__init__",
            "boundaries",
            "budget",
            "compute",
            "continuation",
            "frozen",
            "monitors",
            "screen",
            "stability",
            "stage",
            "train",
            "worker",
            "launch",
        )
    ),
)
FILES = {
    "events.jsonl": 8 << 20,
    "state.pt": 800 << 20,
    "previous.pt": 800 << 20,
    "older.pt": 800 << 20,
    "midpoint.pt": 260 << 20,
    "start.pt": 64 << 20,
}


def request(
    profile, arm, seed, steps, start, resume, method="original", *, extend=False, parent=None
):
    if profile not in train.PROFILES:
        raise ValueError("unapproved profile")
    extra = dict(monitor=monitors.DATA) if profile == "medium" else {}
    if extend:
        if profile != "medium":
            raise ValueError("only the medium study has a continuation")
        extra["extend"] = True
    if (parent is not None) != bool(extend and arm and not start):
        raise ValueError("provide a parent only for a new continuation")
    if arm is None:
        if any(value is not None for value in (seed, steps, resume)) or start:
            raise ValueError("a survey takes only the model profile")
        if profile == "medium":
            extra["method"] = "muon"
        manifest = continuation.MANIFEST if extend else frozen.MANIFEST
        return dict(phase="survey", profile=profile, cache=manifest, **extra)
    recipe = train.Recipe(arm, seed, profile, steps, method, extend=extend).record()
    if parent is not None:
        from . import audit

        binding, result, _ = audit.receipt(parent)
        original = train.Recipe(arm, seed, "medium", continuation.PARENT_STEPS, "muon")
        if (
            binding["packet"]["recipe"] != original.record()
            or result["step"] != original.steps
            or result["files"]["state.pt"] != recipe["parent"]
        ):
            raise ValueError("wrong parent checkpoint")
    if not 0 <= start < steps or bool(start) != (resume is not None):
        raise ValueError("missing or unexpected resume checkpoint")
    checkpoint = None
    if resume:
        meta = json.loads((resume / "reservation.json").read_text())
        result = json.loads((resume / "result.json").read_text())
        checkpoint = result["files"]["state.pt"]
        if (
            meta["packet"]["recipe"] != recipe
            or result["step"] != start
            or checkpoint != frozen.sha(resume / "state.pt")
        ):
            raise ValueError("resume receipt, cursor or digest mismatch")
    return dict(
        phase="train", profile=profile, recipe=recipe, start=start, resume=checkpoint, **extra
    )


def bind_survey(payload, folder, ledgers):
    from . import audit

    if folder is None:
        raise ValueError("training requires a survey")
    plan = audit.survey(folder)
    audit.qualify(plan, train.Recipe.decode(payload["recipe"]), payload["tree"], payload["data"])
    reservation = audit.read(folder / "reservation.json")
    if reservation not in [
        json.loads(row)
        for row in (ledgers / budget.ledger(payload["profile"])).read_text().splitlines()
    ]:
        raise ValueError("survey is missing from this ledger")
    payload["survey"] = plan["app"]
    if payload.get("extend"):
        from . import screen

        payload["funded_by"] = reservation["utc"]
        payload["funding"] = screen.continuation_segments(plan["seconds"], plan["probe_seconds"])


def bind_pilot(payload, folder, ledgers):
    from . import audit

    proof = audit.pilot(folder)
    if not proof["selected"] or any(proof[k] != payload[k] for k in ("profile", "tree", "data")):
        raise ValueError("unqualified stability pilot")
    if audit.read(folder / "reservation.json") not in [
        json.loads(line) for line in (ledgers / budget.LEDGER).read_text().splitlines()
    ]:
        raise ValueError("pilot is missing from this ledger")
    payload.update(pilot=proof["app"], method=proof["selected"])


def packet(work, cache, opts):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if git("status", "--porcelain", "--", *PAYLOAD):
        raise ValueError("commit the exact accelerator source before packing")
    meta = frozen.verify(cache, extend=opts.get("extend", False))
    if opts["profile"] == "medium":
        monitors.verify(cache)
        if opts.get("monitor") != monitors.DATA:
            raise ValueError("missing independent monitor digest")
    if frozen.sha(cache / "ranks.bin") != meta["data"]:
        raise ValueError("unapproved synthetic payload")
    revision = git("rev-parse", "HEAD")
    source = work / "r0.tar"
    git("archive", "--output", str(source), revision, *PAYLOAD)
    tree = hashlib.sha256(git("ls-tree", "-r", revision, "--", *PAYLOAD).encode()).hexdigest()
    return dict(**opts, revision=revision, tree=tree, source=frozen.sha(source), data=meta["data"])


def remote_body():
    # Keep the bootstrap independent of the archive until its digest is checked.
    def worker(lease, evidence, reservation):
        import hashlib
        import json
        import os
        import signal
        import subprocess
        import sys
        import tarfile
        import time
        from pathlib import Path

        if not lease.put("started", True, skip_if_exists=True):
            raise RuntimeError("packet already started, refusing automatic replay")
        t0 = time.monotonic()
        limit = reservation["resources"]["timeout"]
        plan = dict(reservation["packet"], stop_at=t0 + limit - 95)
        source = Path("/packet/r0.tar")
        if hashlib.sha256(source.read_bytes()).hexdigest() != plan["source"]:
            raise ValueError("different source archive")
        with tarfile.open(source) as archive:
            archive.extractall("/opt/r0", filter="data")
        try:
            with subprocess.Popen(
                [sys.executable, "-BPu", "-m", "architecture35.worker", json.dumps(plan)],
                cwd="/opt/r0",
                start_new_session=True,
            ) as child:
                try:
                    code = child.wait(timeout=limit - 50)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                    code = 124
        finally:
            evidence.commit()
        files = {}
        for name in (
            "events.jsonl",
            "state.pt",
            "previous.pt",
            "older.pt",
            "midpoint.pt",
            "start.pt",
        ):
            path = Path("/results") / name
            if path.is_file():
                with path.open("rb") as stream:
                    files[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        return dict(exit_code=code, seconds=time.monotonic() - t0, files=files)

    return worker


def image(modal, work, cache, resume, profile="small"):
    from graph_supply.gpu_budget import environment

    result = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("gcc", "libc6-dev", "libgomp1", "g++")
        .uv_pip_install("torch==2.15.0", "numpy==2.5.5")
        .env(environment(compile_graphs=True))
        .add_local_file(work / "r0.tar", "/packet/r0.tar")
        .add_local_file(cache / "cache.json", "/packet/cache.json")
    )
    if resume:
        result = result.add_local_file(resume / "state.pt", "/packet/resume.pt")
    if profile == "medium":
        for name in monitors.FILES:
            result = result.add_local_file(cache / name, f"/packet/{name}")
    return result


def download(evidence, folder, files):
    for name, digest in files.items():
        size = FILES[name]
        path = folder / name
        for attempt in range(3):
            try:
                with path.with_suffix(".partial").open("wb") as stream:
                    for part in evidence.read_file(name):
                        if stream.tell() + len(part) > size:
                            raise ValueError("oversized evidence")
                        stream.write(part)
                if frozen.sha(path.with_suffix(".partial")) != digest:
                    raise ValueError("different evidence digest")
                path.with_suffix(".partial").replace(path)
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)


def verify_volume(receipt, payload):
    import modal

    record = json.loads(receipt.read_text())
    if record["data"] != payload["data"]:
        raise ValueError("unapproved training inputs")
    volume = modal.Volume.from_id(record["volume"])
    entries = volume.listdir("/")
    size = continuation.SIZE if payload.get("extend") else stage.SIZE
    names = {f"part-{i:04}.z" for i in range((size + stage.CHUNK - 1) // stage.CHUNK)}
    if {item.path.lstrip("/") for item in entries} != names or sum(
        item.size for item in entries
    ) != record["bytes"]:
        raise ValueError("missing staged training inputs")
    return volume.with_mount_options(read_only=True)


def submit(args, work, plan, inputs):
    from mixture367.probe_provider import wait_for_result

    os.environ["MODAL_IMAGE_BUILDER_VERSION"] = "2025.06"
    import modal

    app = modal.App("r0-architecture-35", include_source=False)
    options = dict(plan["resources"])
    for key in ("cpu", "memory"):
        options[key] = tuple(options[key])
    with modal.Volume.ephemeral(environment_name=ENVIRONMENT) as evidence:
        runner = app.function(
            name="screen",
            image=image(modal, work, args.cache, args.resume or args.parent, args.profile),
            volumes={"/results": evidence, "/parts": inputs},
            serialized=True,
            include_source=False,
            **options,
        )(remote_body())
        with (
            modal.enable_output(),
            app.run(environment_name=ENVIRONMENT),
            modal.Dict.ephemeral(environment_name=ENVIRONMENT) as lease,
        ):
            (args.out / "app.json").write_text(json.dumps(dict(id=app.app_id)))
            call = runner.spawn(lease, evidence, plan)
            (args.out / "call.json").write_text(json.dumps(dict(id=call.object_id)))
            result = wait_for_result(
                call, modal.exception.ConnectionError, time.monotonic() + options["timeout"] + 900
            )
        result.update(app=app.app_id, call=call.object_id, actual_usd="NOT_MEASURED")
        download(evidence, args.out, result["files"])
    if "events.jsonl" in result["files"]:
        events = [json.loads(line) for line in (args.out / "events.jsonl").read_text().splitlines()]
        steps = [e["step"] for e in events if e["stage"] == "checkpoint"]
        if steps:
            result["step"] = max(steps)
    (args.out / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    return result["exit_code"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledgers", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, help="temporary read-only cache from stage.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", choices=train.PROFILES, required=True)
    parser.add_argument("--arm", choices=train.ARMS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--survey", type=Path, help="qualifying survey required for training")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--stability-pilot", action="store_true", help="test both repairs on synthetic rows only"
    )
    mode.add_argument("--pilot", type=Path, help="qualify the common method selected by this pilot")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--extend", action="store_true", help="the 10k to 15k follow-up")
    parser.add_argument("--parent", type=Path, help="exact 10k parent for the first segment")
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    from . import audit

    if args.extend:
        from . import watch

        watch.preflight()
    if (args.pilot or args.stability_pilot) and (
        args.profile != "small" or args.arm or args.survey
    ):
        parser.error("repairs are only for a small-width pilot or survey")
    method = audit.survey(args.survey)["method"] if args.survey else "original"
    opts = request(
        args.profile,
        args.arm,
        args.seed,
        args.steps,
        args.start,
        args.resume,
        method,
        extend=args.extend,
        parent=args.parent,
    )
    if args.stability_pilot:
        opts["purpose"] = "stability"
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        payload = packet(work, args.cache, opts)
        phase = opts["phase"]
        if args.pilot:
            bind_pilot(payload, args.pilot, args.ledgers)
        elif phase == "train":
            bind_survey(payload, args.survey, args.ledgers)
            if args.resume:
                prior, _, _ = audit.receipt(args.resume, allow_partial=True)
                if (
                    prior["packet"]["survey"] != payload["survey"]
                    or prior["packet"]["tree"] != payload["tree"]
                ):
                    raise ValueError("resume from different source or survey")
        elif args.survey is not None:
            parser.error("--survey is for paired training only")
        preview = budget.reserve(args.ledgers, phase, payload, dry=True)
        if not args.submit:
            print(json.dumps(preview))
            return 0
        from mixture367.modal_reference import personal_account

        if not (
            args.profile == "medium" or args.pilot or args.stability_pilot or method != "original"
        ):
            parser.error(
                "the original training recipe failed the label check, use a qualified repair"
            )
        if args.receipt is None:
            parser.error("--submit requires --receipt")
        personal_account("pszar92")
        inputs = verify_volume(args.receipt, payload)
        args.out.mkdir(parents=True, exist_ok=False)
        plan = budget.reserve(args.ledgers, phase, payload)
        (args.out / "reservation.json").write_text(json.dumps(plan, indent=2))
        print(json.dumps(plan), flush=True)
        return submit(args, work, plan, inputs)


if __name__ == "__main__":
    raise SystemExit(main())
