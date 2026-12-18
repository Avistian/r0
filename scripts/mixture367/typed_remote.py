"""Use one immutable synthetic graph publication for the two bounded #367 probes."""

import json
import re
import shutil
from collections import Counter
from pathlib import Path

BASES = {f"v2-typed-{k}": f"v2-10000-{k}" for k in ("a", "b")}
REMOTE = "/tmp/r0-graph.zip"


class SegmentPause(Exception):
    """Keep the last resumable checkpoint when the next interval is unlikely to fit."""


def interval_guard(deadline, clock):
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

    return before


def read_pins(path):
    if not path.is_file():
        return None
    data = json.loads(path.read_bytes())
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


def pins():
    if PINS is None:
        raise ValueError("no synthetic bundle pin")
    return PINS


def recipe(control):
    from .typed_schedule import VERSION

    return dict(control, mixture=VERSION, graph_index=pins()["index"], segment_steps=5000)


def check(condition, archive):
    if condition not in BASES:
        if archive is not None:
            raise ValueError("unexpected synthetic archive")
        return
    from .typed_bundle import check_file

    fixed = pins()
    if archive is None or not archive.is_file() or archive.stat().st_size != fixed["size"]:
        raise ValueError("expected the pinned synthetic archive")
    check_file(archive, fixed["archive"])


def publication(plan):
    from .typed_schedule import MONITORS

    if plan["publications"] != dict(typed=pins()["index"], **MONITORS):
        raise ValueError("different synthetic publication")


def summary(plan, settings):
    from . import training_windows, typed_schedule
    from .mixture_schedule import digest

    publication(plan)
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
    publication(audit["schedule"])
    if audit.get("distinct_training_tables") != 10000:
        raise ValueError("incomplete synthetic draw")
    return dict(read_only={}, typed_archive_sha256=pins()["archive"])


def attach(image, archive, scratch, plan):
    """Mount only an independently rehashed copy inside the provider's private staging root."""
    from .typed_bundle import check_file

    fixed = pins()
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
    publication(plan)
    local = scratch / "graph.zip"
    with archive.open("rb") as src, local.open("xb") as dst:
        shutil.copyfileobj(src, dst, length=4 << 20)
    check_file(local, fixed["archive"])
    return image.add_local_file(local, remote_path=REMOTE)


def stage(pool, audit):
    from . import typed_bundle, typed_schedule

    fixed = pins()
    typed_bundle.stage(Path(REMOTE), pool, fixed["index"], fixed["archive"])
    if typed_schedule.manifest(pool, audit["spec"], 0) != audit["schedule"]:
        raise ValueError("different remote training inputs")
