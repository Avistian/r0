"""Reproduce the starting networks on a training-platform CPU and check every GPU hash."""

import argparse
import hashlib
import inspect
import json
import os
import tempfile
import time
from pathlib import Path

from . import audit, budget, frozen, launch, train


def save(path, profile, steps):
    """Emit the common state only once per seed. Refuse any mismatched shared key."""
    import torch

    from architecture35 import frozen, train
    from r0.modules import model

    torch.set_num_threads(1)
    weights, fingerprints = {}, {}
    for seed in frozen.SCHEDULES:
        shared = weights[seed] = {}
        for arm in train.ARMS:
            recipe = train.Recipe(arm, seed, profile, steps)
            net = train.networks(recipe)
            fingerprints[arm, seed] = model.weight_fingerprint(net)
            for name, value in net.state_dict().items():
                if not torch.equal(shared.setdefault(name, value), value):
                    raise ValueError(f"unmatched initialization at {name}")
    torch.save(dict(profile=profile, steps=steps, weights=weights, starts=fingerprints), path)


def restore(net, recipe, path, digest, expected):
    import torch

    from r0.modules import model

    if frozen.sha(path) != digest:
        raise ValueError("different initial weight digest")
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if (
        state["profile"] != recipe.profile
        or state["steps"] != recipe.steps
        or state["starts"][recipe.arm, recipe.seed] != expected
    ):
        raise ValueError("bundle does not match starting weights")
    selected = state["weights"][recipe.seed]
    net.load_state_dict({k: selected[k] for k in net.state_dict()}, strict=True)
    if model.weight_fingerprint(net) != expected:
        raise ValueError("different starting weights")


def from_receipts(net, recipe, initial, run):
    init = audit.read(initial / "reservation.json")["packet"]
    result = audit.read(initial / "result.json")
    first, _, events = audit.receipt(run, allow_partial=True)
    opened = events[2]
    if (
        init["purpose"] != "reconstruct-start"
        or init["survey"] != first["packet"]["survey"]
        or init["tree"] != first["packet"]["tree"]
        or first["packet"]["recipe"] != recipe.record()
        or result["app"] != audit.read(initial / "app.json")["id"]
        or result["call"] != audit.read(initial / "call.json")["id"]
        or opened["stage"] != "open"
        or opened["step"] != 0
    ):
        raise ValueError("unmatched start receipts")
    restore(net, recipe, initial / "state.pt", result["files"]["state.pt"], opened["fingerprint"])


def resources():
    request = budget.resources("survey")
    del request["gpu"]
    return dict(request, memory=[8192, 8192], cpu=[2, 2], timeout=180)


def remote_body():
    def worker(lease, evidence, packet, script):
        import hashlib
        import subprocess
        import sys
        import tarfile
        import time
        from pathlib import Path

        if not lease.put("started", True, skip_if_exists=True):
            raise RuntimeError("initialization already started")
        start = time.monotonic()
        source = Path("/packet/r0.tar")
        if (
            hashlib.sha256(source.read_bytes()).hexdigest() != packet["source"]
            or hashlib.sha256(script.encode()).hexdigest() != packet["script"]
        ):
            raise ValueError("initialization source mismatch")
        with tarfile.open(source) as archive:
            archive.extractall("/opt/r0", filter="data")
        subprocess.run(
            [sys.executable, "-BPu", "-c", script],
            cwd="/opt/r0",
            check=True,
            timeout=130,
        )
        evidence.commit()
        path = Path("/results/state.pt")
        with path.open("rb") as stream:
            files = {path.name: hashlib.file_digest(stream, "sha256").hexdigest()}
        return dict(seconds=time.monotonic() - start, files=files, exit_code=0)

    return worker


def submit(args, work, plan, script):
    from mixture367.probe_provider import wait_for_result

    os.environ["MODAL_IMAGE_BUILDER_VERSION"] = "2025.06"
    import modal

    app = modal.App("r0-architecture-35-initialization", include_source=False)
    options = resources()
    for key in ("cpu", "memory"):
        options[key] = tuple(options[key])
    with modal.Volume.ephemeral(environment_name=launch.ENVIRONMENT) as evidence:
        runner = app.function(
            name="initial",
            image=launch.image(modal, work, args.cache, None),
            volumes={"/results": evidence},
            serialized=True,
            include_source=False,
            **options,
        )(remote_body())
        with (
            modal.enable_output(),
            app.run(environment_name=launch.ENVIRONMENT),
            modal.Dict.ephemeral(environment_name=launch.ENVIRONMENT) as lease,
        ):
            (args.out / "app.json").write_text(json.dumps(dict(id=app.app_id)))
            call = runner.spawn(lease, evidence, plan["packet"], script)
            (args.out / "call.json").write_text(json.dumps(dict(id=call.object_id)))
            result = wait_for_result(call, modal.exception.ConnectionError, time.monotonic() + 780)
        result.update(app=app.app_id, call=call.object_id, actual_usd="NOT_MEASURED")
        launch.download(evidence, args.out, result["files"])
    (args.out / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ledgers", "cache", "out", "survey"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    survey = audit.survey(args.survey)
    recipe = train.Recipe(train.ARMS[0], min(frozen.SCHEDULES), survey["profile"], survey["steps"])
    script = (
        inspect.getsource(save) + f'\nsave("/results/state.pt", {recipe.profile!r}, {recipe.steps})'
    )
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        opts = dict(phase="survey", profile=recipe.profile, recipe=recipe.record())
        packet = launch.packet(work, args.cache, opts)
        launch.bind_survey(packet, args.survey, args.ledgers)
        del packet["recipe"]
        packet.update(
            purpose="reconstruct-start",
            steps=recipe.steps,
            request=resources(),
            script=hashlib.sha256(script.encode()).hexdigest(),
        )
        # Charge a full survey maximum even though this job requests CPU only.
        if not args.submit:
            print(json.dumps(budget.reserve(args.ledgers, "survey", packet, dry=True)))
            return
        from mixture367.modal_reference import personal_account

        personal_account("pszar92")
        args.out.mkdir(parents=True, exist_ok=False)
        plan = budget.reserve(args.ledgers, "survey", packet)
        (args.out / "reservation.json").write_text(json.dumps(plan, indent=2))
        submit(args, work, plan, script)


if __name__ == "__main__":
    main()
