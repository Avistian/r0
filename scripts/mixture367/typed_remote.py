"""Use the immutable synthetic publication associated with each bounded #367 probe."""

import hashlib
import json
import os
import re
import shutil
import signal
import stat
import sys
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from . import blend_schedule, replacement, typed_schedule

BASES = {f"v2-typed-{k}": f"v2-10000-{k}" for k in ("a", "b")}
REMOTE = "/tmp/r0-graph.zip"

# Commit to the verified study, error table, selection, grid and both indices.
# The worker only needs this receipt. Development records stay off the worker.
REPEAT_DECISION_SHA256 = "1f40bd7ca8f133aa05781229abb77db1a50c410d070126719681bf4296802366"


class SegmentPause(Exception):
    """Keep the last resumable checkpoint when the next interval is unlikely to fit."""


def interval_guard(deadline, clock, *, export_start=None):
    """Time complete intervals including validation and saving, excluding initialization."""
    last = None
    times = []

    def before(completed):
        nonlocal last
        now = clock()
        if last is not None:
            times.append(now - last)
        last = now
        remaining = deadline - now
        fastest = min(times[-3:]) if times else None
        estimate = "unknown" if fastest is None else f"{fastest:.1f}"
        print(
            f"stage=training checkpoint={completed} remaining_seconds={remaining:.1f} "
            f"fastest_seconds={estimate}",
            flush=True,
        )
        if len(times) >= 2 and fastest is not None and remaining < fastest:
            raise SegmentPause
        if completed == export_start and times:
            # A checkpoint at the segment boundary without its inference export
            # cannot establish the comparison. Allow for a recent slow interval
            # and leave twenty seconds to write the two predictors.
            required = max(times[-2:]) + 20
            if remaining < required:
                print(f"stage=training export_interval_seconds={required:.1f}", flush=True)
                raise SegmentPause

    return before


def read_pins(path):
    if not path.is_file():
        return None
    return validate_pins(json.loads(path.read_bytes()))


def validate_pins(data):
    if (
        not isinstance(data, dict)
        or set(data) != {"archive", "files", "index", "size"}
        or type(data["files"]) is not int
        or data["files"] != 10160
        or type(data["size"]) is not int
        or not 0 < data["size"] < 12 << 30
        or any(
            not isinstance(data[k], str) or not re.fullmatch("[0-9a-f]{64}", data[k])
            for k in ("archive", "index")
        )
    ):
        raise ValueError("unexpected synthetic bundle pin")
    return data


PINS = read_pins(Path(__file__).with_name("typed-pins.json"))
BLENDS = {
    version: pin
    for name, version in blend_schedule.VERSIONS.items()
    if (pin := read_pins(Path(__file__).with_name(f"{name}-pins.json"))) is not None
}
BASES.update(
    {
        f"v2-{name}-{letter}": f"v2-10000-{letter}"
        for name, version in blend_schedule.VERSIONS.items()
        if version in BLENDS
        for letter in "ab"
    }
)


def pins(version):
    fixed = PINS if version == typed_schedule.VERSION else BLENDS.get(version)
    if fixed is None:
        raise ValueError("no synthetic bundle pin")
    return fixed


def read_decision(folder):
    proof = folder / "repeat-decision.json"
    if not proof.is_file():
        raise ValueError("missing primary decision for the context repeat")
    raw = proof.read_bytes()
    if hashlib.sha256(raw).hexdigest() != REPEAT_DECISION_SHA256:
        raise ValueError("different primary decision for the context repeat")
    return json.loads(raw)


def repeats(folder):
    """Keep the repeat separate even though it uses the same sampling policy."""
    extra = {}
    if sum((folder / f"{name}-repeat-pins.json").is_file() for name in blend_schedule.VERSIONS) > 1:
        raise ValueError("expected a single context repeat")
    for name, key in blend_schedule.VERSIONS.items():
        pin = read_pins(folder / f"{name}-repeat-pins.json")
        if pin is None:
            continue
        if key not in BLENDS or any(
            old and (old["index"] == pin["index"] or old["archive"] == pin["archive"])
            for old in (PINS, *BLENDS.values())
        ):
            raise ValueError("expected a distinct context repeat")
        record = read_decision(folder)
        digests = {"primary", "selection", "errors", "seal", "replay", "original", "index"}
        if (
            set(record) != digests | {"selected"}
            or record["selected"] != name
            or record["original"] != BLENDS[key]["index"]
            or record["index"] != pin["index"]
            or any(
                not isinstance(record[k], str) or not re.fullmatch("[0-9a-f]{64}", record[k])
                for k in digests
            )
        ):
            raise ValueError("different decision or index for the context repeat")
        extra[key] = pin
    return extra


def repeat_conditions(extra):
    return {
        f"v2-{name}-repeat-{letter}": f"v2-10000-{letter}"
        for name, key in blend_schedule.VERSIONS.items()
        if key in extra
        for letter in "ab"
    }


REPEATS = repeats(Path(__file__).parent)
BASES.update(repeat_conditions(REPEATS))


def version(condition):
    if condition not in BASES:
        raise ValueError("unknown synthetic condition")
    name = condition.split("-")[1]
    return typed_schedule.VERSION if name == "typed" else blend_schedule.VERSIONS[name]


def condition_pins(condition):
    key = version(condition)
    if "-repeat-" in condition:
        return REPEATS[key]
    return pins(key)


def recipe(control, condition):
    key = version(condition)
    fixed = condition_pins(condition)
    return dict(control, mixture=key, graph_index=fixed["index"], segment_steps=5000)


def check(condition, archive):
    if condition not in BASES and condition not in replacement.CONDITIONS:
        if archive is not None:
            raise ValueError("unexpected synthetic archive")
        return
    from . import typed_bundle

    fixed = (
        replacement.archive() if condition in replacement.CONDITIONS else condition_pins(condition)
    )
    if archive is None or not archive.is_file() or archive.stat().st_size != fixed["size"]:
        raise ValueError("expected the pinned synthetic archive")
    if condition in replacement.CONDITIONS:
        typed_bundle.stage(archive, None, fixed["index"], fixed["archive"])
    else:
        typed_bundle.check_file(archive, fixed["archive"])


def publication(plan, settings):
    key = settings["mixture"]
    fixed = pins(key)
    if "training_bank" in settings:
        fixed = replacement.publication(settings)
    elif key in REPEATS and settings.get("graph_index") == REPEATS[key]["index"]:
        fixed = REPEATS[key]
    if (
        plan.get("version", key) != key
        or settings.get("graph_index") != fixed["index"]
        or plan["publications"] != dict(typed=fixed["index"], **typed_schedule.MONITORS)
    ):
        raise ValueError("different synthetic publication")
    return fixed


def summary(plan, settings):
    from . import training_windows
    from .mixture_schedule import digest

    publication(plan, settings)
    monitors = typed_schedule.monitors(plan)
    physical = training_windows.sources(plan["training"], settings)
    sources = physical + monitors["validation"] + monitors["balanced_validation"]
    if (
        plan["test"]
        or len(physical) != 10000
        or Counter(row["task_type"] for row in physical)
        != dict(binary=3334, multiclass=3333, regression=3333)
        or any(len({row[k] for row in sources}) != 10160 for k in typed_schedule.KEYS)
    ):
        raise ValueError("different or overlapping synthetic inputs")
    return dict(schedule_sha256=digest(plan), distinct_training_tables=len(physical))


def plan_inputs(audit):
    if "context_policy" in audit["spec"]:
        from .context_probe import check as check_pass

        source = check_pass(audit)
        fixed = publication(audit["schedule"], audit["spec"])
        extra = {}
        if "training_bank" in audit["spec"]:
            extra["training_bank"] = replacement.TAG
        elif fixed not in REPEATS.values():
            raise ValueError("the context study requires the corrected synthetic bank")
        return dict(
            read_only={},
            typed_archive_sha256=fixed["archive"],
            context_parent=source,
            query_sha256=audit["query_sha256"],
            support_sha256=audit["support_sha256"],
            **extra,
        )
    fixed = publication(audit["schedule"], audit["spec"])
    if audit.get("distinct_training_tables") != 10000:
        raise ValueError("incomplete synthetic draw")
    inputs = dict(read_only={}, typed_archive_sha256=fixed["archive"])
    if fixed in REPEATS.values():
        inputs["context_repeat"] = True
    return inputs


def upload_digest(archive, plan):
    fixed = publication(plan, plan["spec"])
    if (
        plan.get("app") != "r0-367-tabicl-probe"
        or plan["spec"].get("graph_index") != fixed["index"]
        or plan.get("typed_archive_sha256") != fixed["archive"]
        or plan["read_only"]
        or archive is None
        or archive.is_symlink()
        or not archive.is_file()
        or archive.stat().st_size != fixed["size"]
    ):
        raise ValueError("unexpected synthetic mount")
    return fixed["archive"]


def prepare_upload(archive, scratch, plan):
    """Prepare and verify a private upload copy before billing or provider access."""
    from .typed_bundle import check_file

    digest = upload_digest(archive, plan)
    local = scratch / "graph.zip"
    with archive.open("rb") as src, local.open("xb") as dst:
        shutil.copyfileobj(src, dst, length=4 << 20)
    check_file(local, digest)
    return local


def check_readonly(archive):
    if sys.platform != "linux" or archive is None:
        raise ValueError("a local Linux archive is required for a read lease")
    info = archive.lstat()
    if (
        not stat.S_ISREG(info.st_mode)
        or stat.S_IMODE(info.st_mode) != 0o400
        or info.st_uid != os.geteuid()
        or info.st_nlink != 1
    ):
        raise ValueError("expected a read-only (0400) archive owned by this user with one link")
    return info


@contextmanager
def linked_upload(archive, scratch, plan):
    """Hold a Linux read lease on a verified private link until the mount is uploaded."""
    from .typed_bundle import check_file

    digest = upload_digest(archive, plan)
    original = check_readonly(archive)
    import fcntl

    local = scratch / "graph.zip"
    os.link(archive, local, follow_symlinks=False)
    if not os.path.samestat(original, local.lstat()):
        raise ValueError("archive changed before linking")
    if signal.getsignal(signal.SIGIO) not in (signal.SIG_DFL, signal.SIG_IGN):
        raise ValueError("an existing signal handler prevents an archive read lease")
    # Poll the lease at both boundaries. Raising from SIGIO could interrupt a ledger write.
    previous = signal.signal(signal.SIGIO, signal.SIG_IGN)
    try:
        with local.open("rb") as handle:
            try:
                # The kernel rejects this if a writer already has the file open.
                fcntl.fcntl(handle, fcntl.F_SETLEASE, fcntl.F_RDLCK)
            except OSError as exc:
                raise ValueError("could not acquire the archive read lease") from exc

            def verify():
                held = os.fstat(handle.fileno())
                if (
                    not os.path.samestat(original, local.lstat())
                    or stat.S_IMODE(held.st_mode) != 0o400
                    or held.st_nlink != 2
                    or fcntl.fcntl(handle, fcntl.F_GETLEASE) != fcntl.F_RDLCK
                ):
                    raise ValueError("archive protection changed or a writer requested access")

            check_file(local, digest)
            yield local, verify
            verify()
            # The mount is complete. Release this name before the network call.
            local.unlink()
    finally:
        signal.signal(signal.SIGIO, previous)
        # If the owner replaced the input while mounting it, cleanup must
        # not remove the last link to the original approved archive.
        if local.exists() and local.stat().st_nlink == 1:
            kept = archive.parent / f"{scratch.name}-recovered.zip"
            os.link(local, kept, follow_symlinks=False)
            print(f"stage=upload recovered={kept.name}", file=sys.stderr, flush=True)


def stage(pool, audit):
    from . import typed_bundle

    fixed = publication(audit["schedule"], audit["spec"])
    typed_bundle.stage(Path(REMOTE), pool, fixed["index"], fixed["archive"])
    if typed_schedule.manifest(pool, audit["spec"], 0) != audit["schedule"]:
        raise ValueError("different remote training inputs")
