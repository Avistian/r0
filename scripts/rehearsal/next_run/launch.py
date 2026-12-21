"""Single-use checks with an empty temporary volume and no access to the real review panel."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

from graph_supply import gpu_budget, modal_cpu

from rehearsal import budget, launch

from . import funding, measure, policy

PAYLOAD = (
    *launch.PAYLOAD,
    *(f"scripts/rehearsal/{name}.py" for name in ("height", "sizes", "width", "ramp")),
    *(
        f"scripts/rehearsal/next_run/{name}.py"
        for name in (
            "__init__",
            "clock",
            "curriculum",
            "packing",
            "runner",
            "session",
            "retain",
            "policy",
            "measure",
            "targets",
            "schedule",
        )
    ),
)
FILES = {"observation.jsonl", "metrics.json", "trace.jsonl.gz", "synthetic-tail.npz", "tail.json"}


def remote():
    def worker(lease, evidence, packet):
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
            raise RuntimeError("diagnostic already started")
        start = time.monotonic()
        limit = start + packet["timeout"] - 40
        source = Path("/packet/r0.tar")
        if hashlib.sha256(source.read_bytes()).hexdigest() != packet["archive"]:
            raise ValueError("unapproved archive")
        with tarfile.open(source) as tar:
            tar.extractall("/opt/r0", filter="data")
        output = Path("/results")
        if not output.is_dir() or (output / packet["job"]).exists():
            raise ValueError("expected a fresh evidence destination")
        request = Path("/tmp/diagnostic.json")
        request.write_text(json.dumps(dict(packet, stop_at=limit - 15)))
        with subprocess.Popen(
            [sys.executable, "-BPu", "-m", "rehearsal.next_run.runner", str(request)],
            cwd="/opt/r0",
            start_new_session=True,
        ) as process:
            try:
                code = process.wait(timeout=max(0, limit - time.monotonic()))
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                code = 124
        files = {}
        remaining = 64 << 20
        for path in (output / packet["job"]).glob("*"):
            if path.is_symlink() or not path.is_file() or path.stat().st_size > remaining:
                raise ValueError("unrecognized diagnostic output")
            with path.open("rb") as f:
                files[path.name] = hashlib.file_digest(f, "sha256").hexdigest()
            remaining -= path.stat().st_size
        evidence.commit()
        # Returning the contents can trigger an object-store upload from the
        # isolated container. Return a small receipt and fetch the files locally.
        return dict(exit_code=code, seconds=time.monotonic() - start, files=files)

    return worker


def commit(folder, files, data):
    if files.keys() != data.keys():
        raise ValueError("missing returned evidence")
    if files.keys() - FILES or sum(map(len, data.values())) > 64 << 20:
        raise ValueError("unrecognized evidence")
    if any(hashlib.sha256(data[k]).hexdigest() != sha for k, sha in files.items()):
        raise ValueError("diagnostic digest mismatch")
    for k, content in data.items():
        with (folder / k).open("xb") as f:
            f.write(content)


def read_evidence(volume, folder, files, *, limit=64 << 20):
    """Fetch only known names and check every digest before publishing any file."""
    if files.keys() - FILES:
        raise ValueError("unrecognized evidence")
    remaining = limit
    data = {}
    for key in files:
        raw = bytearray()
        for chunk in volume.read_file(folder.name + "/" + key):
            if len(chunk) > remaining:
                raise ValueError("evidence size exceeds allowance")
            raw.extend(chunk)
            remaining -= len(chunk)
        data[key] = raw
    commit(folder, files, data)


def qualified(root, revision):
    """Refuse a live test until the same revision has passed synthetic memory qualification."""
    for folder in root.glob("check-*-??"):
        if not (folder / "result.json").is_file():
            continue
        p = json.loads((folder / "reservation.json").read_bytes())["packet"]
        receipt = json.loads((folder / "result.json").read_bytes())
        if (
            p["mode"] not in ("qualify", "sweep")
            or p["revision"] != revision
            or receipt["exit_code"]
            or p["control"] != funding.CONTROL
        ):
            continue
        rows = (folder / "observation.jsonl").read_bytes()
        if hashlib.sha256(rows).hexdigest() != receipt["files"]["observation.jsonl"]:
            raise ValueError("changed capacity receipt")
        checks = [json.loads(line) for line in rows.splitlines()]
        measure.checked([r for r in checks if r["section"] == "qualification"])
        if p["mode"] == "sweep":
            measure.checked_timing(checks)
        return
    raise ValueError("no safe synthetic check for this revision")


def submit(args, work):
    os.environ["MODAL_IMAGE_BUILDER_VERSION"] = "2025.06"
    import modal

    profile = subprocess.check_output(["modal", "profile", "current"], text=True).strip()
    if profile != "pszar92":
        raise ValueError("unexpected Modal profile")
    revision, archive = modal_cpu.packet(work, args.upstream.resolve(), payload=PAYLOAD)
    packet = dict(
        job=f"check-{args.mode}-{args.attempt:02d}",
        archive=archive,
        revision=revision,
        control=funding.CONTROL,
        **policy.spec(args.mode),
    )
    policy.validate(packet)
    if packet["mode"] in policy.LIVE:
        qualified(args.root, revision)
    folder = args.root / packet["job"]
    if folder.exists():
        raise ValueError("use a new diagnostic attempt")
    row = funding.reserve(args.ledgers, args.root, packet)
    folder.mkdir()
    (folder / "reservation.json").write_text(json.dumps(row, indent=2))
    print(
        f"stage=reservation job={packet['job']} max_usd={row['usd']} "
        f"total_reserved_usd={row['reserved_usd']} revision={revision}",
        flush=True,
    )
    options = dict(row["resources"])
    for k in ("cpu", "memory"):
        options[k] = tuple(options[k])
    app = modal.App("r0-1m-short-check", include_source=False)
    image = modal_cpu.image(
        modal,
        work,
        torch_spec="torch==2.15.0",
        environment=gpu_budget.environment(compile_graphs=True),
    )
    with modal.Volume.ephemeral(environment_name=launch.ENVIRONMENT) as evidence:
        runner = app.function(
            name="check",
            image=image,
            serialized=True,
            include_source=False,
            volumes={"/results": evidence},
            **options,
        )(remote())
        with (
            modal.enable_output(),
            app.run(environment_name=launch.ENVIRONMENT),
            modal.Dict.ephemeral(environment_name=launch.ENVIRONMENT) as lease,
        ):
            (folder / "app.json").write_text(json.dumps(dict(id=app.app_id)))
            call = runner.spawn(lease, evidence, packet)
            (folder / "call.json").write_text(json.dumps(dict(id=call.object_id)))
            result = launch.wait(
                call,
                lease,
                None,
                modal.exception.ConnectionError,
                time.monotonic() + packet["timeout"] + 450,
            )
        read_evidence(evidence, folder, result["files"])
    result.update(app=app.app_id, call=call.object_id, actual_usd="NOT_MEASURED")
    (folder / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print("stage=return", json.dumps(result), flush=True)
    return result["exit_code"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=policy.MODES, required=True)
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--ledgers", type=Path)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    item = policy.spec(args.mode)
    if not args.submit:
        print(json.dumps(item, sort_keys=True))
        print("maximum_usd", budget.maximum(item["cores"], item["timeout"]))
        return 0
    if not all((args.root, args.ledgers, args.upstream)) or not 1 <= args.attempt <= 99:
        parser.error("supply the rehearsal directories and an attempt number from 1 through 99")
    with tempfile.TemporaryDirectory() as work:
        return submit(args, Path(work))


if __name__ == "__main__":
    raise SystemExit(main())
