"""Model-independent draws from the four active pinned #367 synthetic pools."""

import hashlib
import json
import sys
import time
from collections import Counter, defaultdict, deque

import numpy as np

from . import training_windows, typed_schedule
from .context_screen import class_count, inspect
from .nominal import POLICIES
from .pilot import ARMS, validate
from .similarity_screen import PINS


def weights(value):
    """Integer shares, e.g. native=3,history=1. A single arm needs no weight."""
    result = {}
    for pair in value.split(","):
        arm, sep, raw = pair.partition("=")
        share = int(raw) if sep else 1
        if arm not in ARMS or arm in result or share <= 0:
            raise ValueError("use distinct active arms with positive weights")
        result[arm] = share
    return {arm: result[arm] for arm in ARMS if arm in result}


def read_pools(root):
    pins = json.loads(PINS.read_bytes())
    pools = {}
    for arm in ARMS:
        pool = root / arm / "pool"
        if validate(pool, pins[arm])["arm"] != arm:
            raise ValueError("wrong pool arm")
        with (pool / "selection.jsonl").open() as stream:
            rows = [
                dict(
                    arm=arm,
                    **{
                        k: row[k]
                        for k in (
                            "identity",
                            "sha256",
                            "source_sha256",
                            "block",
                            "task_type",
                            "active",
                        )
                    },
                )
                for row in map(json.loads, stream)
                if row["slot"] is not None
            ]
        if len(rows) != 10000 or len({r["source_sha256"] for r in rows}) != len(rows):
            raise ValueError("unexpected pool inventory")
        pools[arm] = rows
    return pools, {a: pins[a] for a in ARMS}


def draw(pools, shares, count, seed, seen, *, reject=None):
    """Weighted round robin. Never cycle a short arm or count a shared source twice."""
    queues = {}
    for arm in shares:
        rows = list(pools[arm])
        np.random.default_rng([seed, ARMS.index(arm)]).shuffle(rows)
        queues[arm] = rows
    total = sum(shares.values())
    credit = Counter()
    result = []
    for _ in range(count):
        credit.update(shares)
        arm = max(shares, key=credit.__getitem__)
        credit[arm] -= total
        while queues[arm]:
            row = queues[arm].pop()
            if row["source_sha256"] not in seen:
                if reject is not None and reject(row, len(result)):
                    continue
                seen.add(row["source_sha256"])
                result.append(row)
                break
        else:
            raise ValueError(f"insufficient unique {arm} tables for this schedule")
    return result


def eligible(pools, task, blocks):
    return {
        arm: [
            row
            for row in rows
            if row["block"] in blocks
            and (task == "shared" or (task == "regression") == (row["task_type"] == "regression"))
        ]
        for arm, rows in pools.items()
    }


def schedule(pools, spec, *, reject=None):
    task = spec["task"]
    hold = {arm: 1 for arm in ARMS}
    seen = set()
    # Reserve both evaluation sets before drawing any training tables.
    test = draw(eligible(pools, task, [95]), hold, 384, 369, seen)
    validation = draw(eligible(pools, task, [94]), hold, spec["validation"], 368, seen)
    shares = weights(spec["mixture"])
    training = draw(
        eligible(pools, task, range(86, 94)),
        shares,
        spec["steps"] * spec["batch"],
        spec.get("data_seed", spec["seed"]),
        seen,
        reject=reject,
    )
    if {r["arm"] for r in training} != set(shares):
        raise ValueError("too few draws to represent every requested arm")
    all_rows = training + validation + test
    for key in ("identity", "sha256"):
        if len({r[key] for r in all_rows}) != len(all_rows):
            raise ValueError(f"duplicate table {key} in mixture plan")
    return dict(training=training, validation=validation, test=test)


def digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def training_context(spec, step):
    """One-based training updates. Validation stays at the original context length."""
    stage = spec.get("context_stage")
    return stage[1] if stage and step > stage[0] else spec["context"]


def monitor_candidates(pools, splits):
    """Recreate the same prefix before and after the vocabulary metadata is attached."""
    seen = {r["source_sha256"] for r in splits["test"]}
    candidates = draw(eligible(pools, "shared", [94]), {arm: 1 for arm in ARMS}, 768, 368, seen)
    if [r["identity"] for r in candidates[:64]] != [
        r["identity"] for r in splits["validation"][:64]
    ]:
        raise ValueError("unexpected balanced validation prefix")
    return candidates[64:]


def balanced(root, pools, splits):
    """Eight tasks of each type per source, between validation and transfer in block 94."""
    counts = Counter()
    rows = []
    for r in monitor_candidates(pools, splits):
        n = class_count(root, r)
        task = "regression" if not n else "binary" if n == 2 else "multiclass"
        key = r["arm"], task
        if counts[key] < 8:
            rows.append(dict(r, effective_task=task))
            counts[key] += 1
            if len(rows) == 96:
                break
    combined = rows + splits["training"] + splits["validation"][:64] + splits["test"]
    if len(rows) != 96 or len({r["source_sha256"] for r in combined}) != len(combined):
        raise ValueError("expected 96 independent balanced validation tables")
    return rows


def training_screen(root, row, spec):
    if "support_screen" not in spec:
        return inspect(root, row, spec["context"], aliases=True)
    if spec["support_screen"] == "windows-v1":
        return inspect(root, row, spec["context"], aliases=True, windows=True)
    # Check every support length so an update extension cannot change earlier admissions.
    stage = spec.get("context_stage")
    sizes = (spec["context"],) + ((stage[1],) if stage else ())
    return inspect(root, row, spec["context"], aliases=True, supports=sizes)


def replace_aliases(root, pools, spec, splits, flagged, rejected):
    """Keep the original v3 draw positions. Fill holes from the opposite end of the same queue."""
    spare = defaultdict(deque)
    queues = eligible(pools, spec["task"], range(86, 94))
    arms = weights(spec["mixture"])
    frequency = Counter(r["source_sha256"] for arm in arms for r in queues[arm])
    for arm in arms:
        rows = queues[arm]
        seed = spec.get("data_seed", spec["seed"])
        np.random.default_rng([seed, ARMS.index(arm)]).shuffle(rows)
        # A shared source near this end of a queue can occur early in the
        # other arm. Prefer unique spares without looking ahead in the draw.
        rows.sort(key=lambda r: frequency[r["source_sha256"]] > 1)
        for row in rows:
            spare[arm, row["task_type"]].append(row)
    held = splits["validation"] + splits["test"]
    used = {r["source_sha256"] for r in held}
    deferred = defaultdict(deque)
    for pos, original in enumerate(splits["training"]):
        row = original
        reason = flagged.get(row["identity"])
        if reason is None and row["source_sha256"] in used:
            # An extension can reach a slot already consumed as an earlier replacement.
            reason = "prior_replacement"
        if reason is None:
            used.add(row["source_sha256"])
            continue
        key = row["arm"], row["task_type"]
        wanted = class_count(root, original)
        queue = spare[key]
        matches = deferred[key, wanted]
        while reason:
            rejected.append(
                dict(position=pos, arm=row["arm"], identity=row["identity"], reason=reason)
            )
            # A stored ten-class schema can encode a binary episode. Preserve
            # the effective vocabulary size and save other spares for later.
            while True:
                if matches:
                    row = matches.popleft()
                elif queue:
                    row = queue.popleft()
                else:
                    raise ValueError(f"no same-arm, same-task replacement for slot {pos}")
                if row["source_sha256"] in used:
                    continue
                count = class_count(root, row)
                if count == wanted:
                    break
                deferred[key, count].append(row)
                rejected.append(
                    dict(
                        position=pos,
                        arm=row["arm"],
                        identity=row["identity"],
                        reason="deferred_class_count",
                    )
                )
            reason = training_screen(root, row, spec)
        splits["training"][pos] = row
        used.add(row["source_sha256"])
    rejected.sort(key=lambda r: r["position"])
    all_rows = held + splits["training"]
    for field in ("identity", "sha256", "source_sha256"):
        if len({r[field] for r in all_rows}) != len(all_rows):
            raise ValueError(f"duplicated {field} after replacement")


def manifest(root, spec, *, validation_extension=0, progress=False):
    if spec.get("mixture") in typed_schedule.VERSIONS:
        return typed_schedule.manifest(root, spec, validation_extension)
    stage = spec.get("context_stage")
    if "support_screen" in spec and (
        spec["support_screen"] not in ("exact-v1", "windows-v1")
        or spec.get("schedule_version") != 4
    ):
        raise ValueError("the exact support screen requires schedule v4")
    if "target_policy" in spec and (
        spec["target_policy"] != "binary-v1"
        or spec.get("schedule_version") != 4
        or spec["task"] != "shared"
    ):
        raise ValueError("the binary target policy requires a shared v4 schedule")
    if "observation" in spec and (
        spec["observation"] not in POLICIES or spec.get("schedule_version") not in (3, 4)
    ):
        raise ValueError("recognized categorical observations require schedule v3 or v4")
    if stage is not None and (
        spec.get("schedule_version") not in (2, 3, 4)
        or type(stage) is not list
        or len(stage) != 2
        or any(type(x) is not int for x in stage)
        or not 0 < stage[0] < spec["steps"]
        or not spec["context"] < stage[1] <= 3072
    ):
        raise ValueError(
            "use a longer context after an intermediate update on schedule v2, v3 or v4"
        )
    windows = spec.get("support_screen") == "windows-v1"
    steps = training_windows.steps_per_pass(spec) if windows else spec["steps"]
    total = steps * spec["batch"]
    started = time.monotonic()

    def report(phase, count):
        if progress:
            print(
                f"stage=data {phase} sources={count}/{total} "
                f"elapsed_seconds={time.monotonic() - started:.1f}",
                file=sys.stderr,
                flush=True,
            )

    report("screening", 0)
    pools, pins = read_pools(root)
    # Archived plans predate the schedule_version field. Reproduce their
    # context-only vocabulary exactly when resuming or scoring them.
    version = spec.get("schedule_version", 1)
    if version not in (1, 2, 3, 4):
        raise ValueError("unsupported mixture schedule version")
    rejected = []
    flagged = {}
    next_report = 500

    def reject(record, position):
        nonlocal next_report
        if progress and position >= next_report:
            report("screening", position)
            next_report += 500
        if version == 4:
            reason = training_screen(root, record, spec)
            if reason and (
                reason in ("class_recode", "affine_recode") or reason.startswith("support_")
            ):
                flagged[record["identity"]] = reason
                return False
        else:
            reason = inspect(root, record, spec["context"])
        if reason is None:
            return False
        rejected.append(
            dict(position=position, arm=record["arm"], identity=record["identity"], reason=reason)
        )
        return True

    draw_spec = dict(spec, steps=steps, validation=spec["validation"] + validation_extension)
    splits = schedule(pools, draw_spec, reject=reject if version >= 3 else None)
    if version == 4:
        if flagged:
            report("checking_replacements", total)
        replace_aliases(root, pools, spec, splits, flagged, rejected)
    report("screened", len(splits["training"]))
    if version >= 3:
        splits["rejected"] = rejected
    if "validation_mix" in spec:
        if (
            spec["validation_mix"] != "balanced-v1"
            or version != 4
            or spec["task"] != "shared"
            or spec["validation"] != 64
        ):
            raise ValueError("balanced-v1 requires the shared schedule v4 and 64 validation tables")
        splits["validation_mix"] = spec["validation_mix"]
        splits["balanced_validation"] = balanced(root, pools, splits)
    if version >= 2:
        for rows in (
            splits["training"],
            splits["validation"],
            splits["test"],
            splits.get("balanced_validation", []),
        ):
            for record in rows:
                if record["arm"] == "equal-weight":
                    record["vocabulary"] = "declared"
    if windows:
        splits["training"] = training_windows.expand(
            splits["training"], spec.get("data_seed", spec["seed"])
        )
    return dict(
        version=version,
        publications=pins,
        context=spec["context"],
        queries=spec["queries"],
        batch=spec["batch"],
        task=spec["task"],
        **({"context_stage": stage} if stage else {}),
        **({"observation": spec["observation"]} if "observation" in spec else {}),
        **({"target_policy": spec["target_policy"]} if "target_policy" in spec else {}),
        **({"support_screen": spec["support_screen"]} if "support_screen" in spec else {}),
        **splits,
    )


def extra_validation(root, spec, original, count, *, skip=0):
    """Extend validation without altering the training or reserved test stream."""
    if type(count) is not int or count < 1:
        raise ValueError("expected a positive number of additional validation tables")
    if type(skip) is not int or skip < 0:
        raise ValueError("expected a nonnegative validation offset")
    n = spec["validation"]
    extended = manifest(root, spec, validation_extension=skip + count)
    if dict(extended, validation=extended["validation"][:n]) != original:
        raise ValueError("validation extension would change the original schedule")
    extra = extended["validation"][n + skip :]
    ids = {r["source_sha256"] for r in original.get("balanced_validation", [])}
    if any(r["source_sha256"] in ids for r in extra):
        raise ValueError("transfer tables overlap balanced validation")
    return extra
