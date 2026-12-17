"""Model-independent draws from the four active pinned #367 synthetic pools."""

import hashlib
import json
from collections import Counter

import numpy as np

from .context_screen import inspect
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


def manifest(root, spec):
    stage = spec.get("context_stage")
    if "observation" in spec and (
        spec["observation"] not in POLICIES or spec.get("schedule_version") != 3
    ):
        raise ValueError("recognized categorical observations require schedule v3")
    if stage is not None and (
        spec.get("schedule_version") not in (2, 3)
        or type(stage) is not list
        or len(stage) != 2
        or any(type(x) is not int for x in stage)
        or not 0 < stage[0] < spec["steps"]
        or not spec["context"] < stage[1] <= 3072
    ):
        raise ValueError("use a longer context after an intermediate update on schedule v2 or v3")
    pools, pins = read_pools(root)
    # Archived plans predate the schedule_version field. Reproduce their
    # context-only vocabulary exactly when resuming or scoring them.
    version = spec.get("schedule_version", 1)
    if version not in (1, 2, 3):
        raise ValueError("unsupported mixture schedule version")
    rejected = []

    def reject(record, position):
        reason = inspect(root, record, spec["context"])
        if reason is None:
            return False
        rejected.append(
            dict(position=position, arm=record["arm"], identity=record["identity"], reason=reason)
        )
        return True

    splits = schedule(pools, spec, reject=reject if version == 3 else None)
    if version == 3:
        splits["rejected"] = rejected
    if version in (2, 3):
        for rows in (splits["training"], splits["validation"], splits["test"]):
            for record in rows:
                if record["arm"] == "equal-weight":
                    record["vocabulary"] = "declared"
    return dict(
        version=version,
        publications=pins,
        context=spec["context"],
        queries=spec["queries"],
        batch=spec["batch"],
        task=spec["task"],
        **({"context_stage": stage} if stage else {}),
        **({"observation": spec["observation"]} if "observation" in spec else {}),
        **splits,
    )


def extra_validation(root, spec, original, count, *, skip=0):
    """Extend validation without altering the training or reserved test stream."""
    if type(count) is not int or count < 1:
        raise ValueError("expected a positive number of additional validation tables")
    if type(skip) is not int or skip < 0:
        raise ValueError("expected a nonnegative validation offset")
    n = spec["validation"]
    extended = manifest(root, dict(spec, validation=n + skip + count))
    if dict(extended, validation=extended["validation"][:n]) != original:
        raise ValueError("validation extension would change the original schedule")
    return extended["validation"][n + skip :]
