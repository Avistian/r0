"""Validate the selected synthetic parent and the two schedules before a context trial."""

import hashlib
import json
import re
import sys
from collections import Counter

from . import context_training, reference_resume

REVISION = "03efa5b8d96b114ea18b10220142b0e210c959dd"


def attempt_timer(started, ready, start_step, clock, cuda):
    """Keep the per-attempt high-water mark and clock even if only a checkpoint survives."""

    def measure():
        cuda.synchronize()
        return dict(
            start_step=start_step,
            staging_seconds=ready - started,
            seconds=clock() - ready,
            peak_gib=cuda.max_memory_allocated() / 2**30,
        )

    return measure


def matches_parent(source, pin):
    return (
        source.get("revision") == REVISION
        and source.get("schedule_sha256") == pin["schedule"]
        and re.fullmatch(r"[a-f0-9]{32}", source.get("evidence_key", ""))
        and re.fullmatch(r"[a-f0-9]{64}", source.get("audit_sha256", ""))
    )


def parent_reference(spec, source):
    base = context_training.parent_spec(spec)
    pin = context_training.PINS[spec["seed"]]
    if (
        source.get("spec") != base
        or source.get("context_repeat") is not True
        or not matches_parent(source, pin)
        or source.get("segment", {}).get("end_step") != base["steps"]
    ):
        raise ValueError("unmatched context parent reservation")
    return {k: source[k] for k in ("evidence_key", "revision", "schedule_sha256", "audit_sha256")}


def parent(folder, ledger, spec):
    from . import collect_reference

    record, _ = collect_reference.reservation(folder, ledger)
    source = parent_reference(spec, record)
    files = collect_reference.read(folder / "manifest.json")
    if not collect_reference.validate(files, record) or any(
        reference_resume.digest(folder / name) != checksum for name, checksum in files.items()
    ):
        raise ValueError("incomplete or changed context parent")
    measurement = collect_reference.read(folder / "measurement.json")
    pin = context_training.PINS[spec["seed"]]
    if (
        measurement["status"] != "MEASURED"
        or measurement["diagnostic_only"] is not True
        or measurement["spec"] != record["spec"]
        or measurement["steps"] != 10000
        or measurement["tables"] != 40000
        or measurement["query_targets"] != 10240000
        or measurement["fingerprint"] != pin["weights"]
        or measurement["schedule_sha256"] != pin["schedule"]
        or any(files[k + ".npz"] != pin[k] for k in ("classification", "regression"))
    ):
        raise ValueError("wrong context parent measurement")
    return source


def check(audit):
    from .mixture_schedule import digest

    spec = audit["spec"]
    context_training.parent_spec(spec)
    seed = spec["seed"]
    source = audit.get("context_parent", {})
    name, pin, checks, _ = context_training.binding(spec)
    counts = audit.get("training_views", {})
    original = {key: value for key, value in audit.items() if key != "continuation"}
    if (
        set(source) != {"revision", "schedule_sha256", "evidence_key", "audit_sha256"}
        or not matches_parent(source, context_training.PINS[seed])
        or audit.get("distinct_training_tables") != 10000
        or counts.get("tables") != 10000
        or counts.get("queries") != 2560000
        or audit.get("query_sha256") != pin["queries"]
        or audit.get("support_sha256") != pin[spec["context_policy"] + "_support"]
        or counts.get("context_rows") != context_training.labeled_positions(spec)
        or audit["schedule_sha256"] != digest(audit["schedule"])
        or audit["schedule_sha256"] != pin[spec["context_policy"]]
        or digest(original) != checks[name]
    ):
        raise ValueError("invalid context pass or starting point")
    return source


def update_hashes(queries, support, identity, view, targets):
    """Match the independently derived order, vocabulary and labels without exporting rows."""

    def encode(*parts):
        return json.dumps(parts, separators=(",", ":"), allow_nan=False).encode()

    queries.update(encode(identity, view.classes, view.query_ids, targets))
    support.update(encode(identity, view.row_ids[: view.context_count], view.context_targets))


def paired_dry_runs(folder, plan, spec_for):
    """The first reservation needs both complete pairs, for this revision and archive."""
    from . import replacement
    from .collect_reference import read
    from .mixture_schedule import digest

    reports = {}
    parents = {}
    _, _, audits, conditions = context_training.binding(plan["spec"])
    for name in conditions:
        dry = read(folder / (name + ".json"))
        expected = spec_for(name)
        seed = expected["seed"]
        policy = expected["context_policy"]
        _, pin, _, _ = context_training.binding(expected)
        source = dry.get("context_parent", {})
        if (
            dry.get("mode") != "DRY_RUN"
            or "continuation" in dry
            or dry.get("revision") != plan["revision"]
            or dry.get("seed") != seed
            or dry.get("spec") != expected
            or dry.get("typed_archive_sha256") != plan["typed_archive_sha256"]
            or dry.get("schedule_sha256") != pin[policy]
            or dry.get("support_sha256") != pin[policy + "_support"]
            or dry.get("query_sha256") != pin["queries"]
            or dry.get("audit_sha256") != audits[name]
            or not matches_parent(source, context_training.PINS[seed])
            or ("training_bank" in expected and digest(source) != replacement.PARENTS[seed])
            or source != parents.setdefault(seed, source)
            or (seed == plan["seed"] and source != plan["context_parent"])
            or (
                expected == plan["spec"]
                and "continuation" not in plan
                and dry["audit_sha256"] != plan["audit_sha256"]
            )
        ):
            raise ValueError(f"unmatched context dry run for {name}")
        reports[name] = dry["audit_sha256"]
    return reports


def preflight(pool, spec, folder, ledger):
    """Check all the actual payloads before reserving a worker."""
    from . import mixture_schedule, tabicl_train
    from .tabicl_reference import coverage

    source = parent(folder, ledger, spec)
    plan = mixture_schedule.manifest(pool, spec)
    counts = Counter()
    queries, support = hashlib.sha256(), hashlib.sha256()
    for i, record in enumerate(plan["training"], 1):
        size = spec["context"] * record["context_windows"]
        view, labels = tabicl_train.sample(pool, record, size, spec["queries"])
        if (
            view.context_count != size
            or view.task_type != record["task_type"]
            or len(labels) != spec["queries"]
            or (
                view.classes
                and (
                    set(view.context_targets) != set(view.classes)
                    or set(labels) - set(view.classes)
                )
            )
        ):
            raise ValueError("different context training view or vocabulary")
        coverage(counts, view)
        update_hashes(queries, support, record["identity"], view, labels)
        if i % 1000 == 0:
            print(f"stage=preflight verified={i}/10000", file=sys.stderr, flush=True)
    for r in plan["validation"] + plan["balanced_validation"]:
        tabicl_train.sample(pool, r, spec["context"], spec["queries"])
    data = dict(
        schedule=plan,
        schedule_sha256=mixture_schedule.digest(plan),
        spec=spec,
        context_parent=source,
        query_sha256=queries.hexdigest(),
        support_sha256=support.hexdigest(),
        training_views=dict(counts),
        distinct_training_tables=len({r["identity"] for r in plan["training"]}),
    )
    check(data)
    return data


def initial(root, audit):
    """Read the two original weight files only on the first attempt."""
    key = check(audit)["evidence_key"]
    if "continuation" in audit:
        return None
    path = root / key
    if (
        path.is_symlink()
        or reference_resume.digest(path / "audit.json") != audit["context_parent"]["audit_sha256"]
    ):
        raise ValueError("different context parent audit")
    return path
