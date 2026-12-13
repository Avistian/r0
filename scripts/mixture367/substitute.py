"""Plan one E2 substitution from existing local schedules. Never materialize training data."""

import hashlib
import json
from collections import Counter, defaultdict, deque
from fractions import Fraction
from pathlib import Path

from evidence367 import checked, cli, digest, name, number, parse, record, require

COMPONENTS = (
    "topology-functions",
    "parent-aggregation",
    "root-noise-hyperpriors",
    "fitted-direct-trees",
    "typed-readout",
    "observation-process",
    "task-shape",
)
FACTORS = ("mechanism", "sampling_law")


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def inventory(root, entry):
    receipt = record(root, entry, "published")
    folder = Path(entry["published"]).parent
    require(
        receipt["version"] == "pilot-367-schedule-v1" and receipt["status"] == "READY",
        "expected a ready pilot assembly",
    )
    raw = checked(root, folder / "selection.jsonl", receipt["ledger"])
    rows = [parse(line) for line in raw.splitlines()]
    schedule = parse(checked(root, folder / "ready/schedule.json", receipt["schedule"]))
    for key in ("recipe", "identity", "plan", "ledger"):
        require(digest(receipt[key]) == schedule[key], "schedule receipt mismatch")
    body = dict(recipe=schedule["recipe"], tasks=schedule["tasks"])
    require(fingerprint(body) == receipt["identity"], "changed prepared identity")
    counts = Counter(r["decision"] for r in rows)
    require(
        counts == receipt["decisions"]
        and set(counts) <= {"scheduled", "surplus", "refused", "unselected"}
        and all(r["attempted"] is True for r in rows)
        and len(rows) == receipt["attempts"]
        and counts["refused"] == receipt["refused"],
        "attempt ledger mismatch",
    )
    selected = []
    for row in rows:
        scheduled = row["decision"] == "scheduled"
        refused = row["decision"] == "refused"
        require(
            bool(row["failure"]) == refused
            and row["accepted"] is (not refused)
            and row["selected"] is (row["decision"] in ("scheduled", "surplus")),
            "selection contradicts decision",
        )
        if not scheduled:
            require(row["slot"] is None, "unscheduled slot")
            continue
        require(
            type(row["slot"]) is int
            and type(row["active"]) is int
            and 1 <= row["active"] <= 512
            and type(row["classes"]) is int
            and row["task_type"] in ("binary", "multiclass", "regression")
            and (
                (row["classes"] == 0 and row["task_type"] == "regression")
                or (row["classes"] == 2 and row["task_type"] == "binary")
                or (row["classes"] > 2 and row["task_type"] == "multiclass")
            ),
            "invalid scheduled task",
        )
        name(row["shape"])
        name(row["family"])
        selected.append(row)
    selected.sort(key=lambda r: r["slot"])
    for key in ("identity", "sha256", "source_sha256"):
        require(
            len({digest(r[key]) for r in selected}) == len(selected), "duplicate selected source"
        )
    require(
        len(selected) == receipt["tasks"] == len(schedule["tasks"]) > 0
        and receipt["examples"] == 1024 * len(selected),
        "wrong exposure",
    )
    for slot, (row, task) in enumerate(zip(selected, schedule["tasks"], strict=True)):
        require(
            row["slot"] == slot
            and task
            == dict(
                identity=row["identity"],
                stratum=row["family"],
                size=row["size"],
                sha256=row["sha256"],
            ),
            "schedule and ledger disagree",
        )
    summary = {
        k: receipt[k]
        for k in (
            "arm",
            "seed",
            "tasks",
            "attempts",
            "refused",
            "ledger",
            "schedule",
            "recipe",
            "identity",
            "decisions",
        )
    }
    for key in ("prep_seconds", "assembly_seconds", "payload_bytes"):
        summary[key] = number(receipt[key])
    summary.update(entry)
    exposed = {digest(r["source_sha256"]) for r in rows if r.get("source_sha256") is not None}
    return selected, summary, exposed


def challenges(records, reference, sources, removed, inserted, count):
    families = Counter(r["family"] for r in reference)
    families[removed] -= count
    require(families[removed] >= 0, "displacement exceeds reference mass")
    familiar = {f for f, n in families.items() if n > 0}
    exposure = {r["family"] for r in reference} | {inserted}
    holdouts = set()
    roles = set()
    for challenge in records:
        source = digest(challenge["source_sha256"])
        require(source not in sources, "duplicate or exposed challenge source")
        sources.add(source)
        family = name(challenge["family"])
        role = challenge["role"]
        roles.add(role)
        if role == "familiar":
            require(family in familiar, "familiar mechanism must remain in both arms")
        if role == "held_out":
            require(family not in exposure, "held-out mechanism occurs in training")
            holdouts.add(family)
    require(
        roles == {"familiar", "held_out", "independent"}, "require three separate challenge roles"
    )
    return sorted(holdouts)


def trace(row):
    return {
        k: row[k]
        for k in (
            "block",
            "address",
            "slot",
            "identity",
            "source_sha256",
            "sha256",
            "family",
            "task_type",
            "classes",
            "active",
            "shape",
            "operation",
        )
    }


def analyze(root, plan):
    """Check declared factors and match whole scheduled tasks without generating replacements."""
    component = plan["component"]
    factor = plan["factor"]
    require(component in COMPONENTS and factor in FACTORS, "unknown component or factor")
    for entry in (plan["reference"], plan["donor"]):
        fields = {"published", "published_sha256", "family", *FACTORS}
        require(set(entry) in (fields, fields | {"shape_filter"}), "unknown schedule controls")
    reference, base, reference_sources = inventory(root, plan["reference"])
    donor, source, donor_sources = inventory(root, plan["donor"])
    require(
        base["seed"] == source["seed"] in (36701, 36702) and base["identity"] != source["identity"],
        "expected distinct schedules with matching training seed",
    )
    require(
        [k for k in FACTORS if digest(base[k]) != digest(source[k])] == [factor],
        "declare exactly one changed factor",
    )
    mass = Fraction(name(plan["mass"]))
    count = mass * len(reference)
    require(0 < mass <= 1 and count.denominator == 1, "mass must displace whole slots")
    needed = int(count)
    removed, inserted = name(base["family"]), name(source["family"])
    held = challenges(
        plan["challenges"], reference, reference_sources | donor_sources, removed, inserted, needed
    )
    if component == "task-shape":
        for arm in (base, source):
            shape = arm["shape_filter"]
            require(
                set(shape) == {"shape", "active"}
                and name(shape["shape"])
                and type(shape["active"]) is int
                and 1 <= shape["active"] <= 512,
                "invalid shape filter",
            )
        require(base["shape_filter"] != source["shape_filter"], "unchanged shape")
    else:
        require(
            "shape_filter" not in base and "shape_filter" not in source, "unexpected shape filter"
        )

    def eligible(row, entry):
        return row["family"] == entry["family"] and all(
            row[k] == v for k, v in entry.get("shape_filter", {}).items()
        )

    seen = {r[k] for r in reference for k in ("identity", "sha256", "source_sha256")}

    def key(row):
        fixed = (row["task_type"], row["classes"])
        return fixed if component == "task-shape" else (*fixed, row["active"], row["shape"])

    def order(row):
        return fingerprint([base["seed"], component, factor, row["identity"]])

    pool = defaultdict(deque)
    overlap = 0
    for row in sorted(donor, key=order):
        if not eligible(row, source):
            continue
        if any(row[k] in seen for k in ("identity", "sha256", "source_sha256")):
            overlap += 1
            continue
        pool[key(row)].append(row)
    changes = []
    for row in sorted(reference, key=order):
        if eligible(row, base) and pool[key(row)]:
            replacement = pool[key(row)].popleft()
            changes.append(dict(slot=row["slot"], remove=trace(row), insert=trace(replacement)))
            if len(changes) == needed:
                break
    report = dict(
        component=component,
        factor=factor,
        settings_sha256=digest(plan["settings_sha256"]),
        reference=base,
        donor=source,
        required=needed,
        matched=len(changes),
        overlap_excluded=overlap,
        mass=str(mass),
        holdouts=held,
        challenges=plan["challenges"],
        changes=[],
        query_targets=1024 * len(reference),
        rows=4096 * len(reference),
        context_rows=3072 * len(reference),
        resource_match="NOT_MEASURED",
        intervention="DECLARED_ONLY",
    )
    if len(changes) < needed:
        return dict(report, status="HOLD", reason="INSUFFICIENT_MATCHED_SLOTS")
    counts = Counter(r["family"] for r in reference)
    report["changed_feature_cells"] = 4096 * sum(
        c["insert"]["active"] - c["remove"]["active"] for c in changes
    )
    report["original"] = dict(counts)
    report["displaced"] = {removed: needed}
    counts[removed] -= needed
    counts[inserted] += needed
    return dict(
        report,
        status="PLAN_ONLY",
        proposed=dict(+counts),
        changes=sorted(changes, key=lambda c: c["slot"]),
    )


if __name__ == "__main__":
    cli(analyze)
