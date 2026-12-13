"""Report a research comparison separately from production and from the 1200-draw challenge."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
from allocation_decision import gates
from joint_validation import SIZE, disjoint, partition
from portfolio import ledger
from robust_report import save
from shape_confirm import result_directory
from shape_lock import lock
from upstream import PIN

REQUIRED = {
    "synthetic",
    "volume",
    "source",
    "real",
    "speed",
    "regression",
    "metadata",
    "complete",
    "shares",
}


def verdict(checks):
    return "GO" if checks.keys() == REQUIRED and all(v is True for v in checks.values()) else "HOLD"


def v5_volume(rows):
    return bool(rows) and all(
        r["attempts"] == 1200
        and 1000 <= r["delivered"] <= 1200
        and min(r["wide"], r["narrow"], r["masked"], r["dependent_masks"]) > 0
        for r in rows
    )


def read(path):
    return json.loads(path.read_bytes())


def verify_sources(
    o, j, records, elapsed, *, budget=2400, strata=False, shifted=False, balanced=False, focus=False
):
    # Reopen the exact proposed sources, including refusals at the task filter.
    offsets = partition(j)[1]
    bank = o / f"bank{j}"
    sources = {}
    for seed in offsets:
        for record in ledger(bank / str(seed) / "choices.jsonl"):
            row = record["breadth"]
            sources[row["address"]] = (bank, row)
    for family in ("wide", "shape"):
        root = o / f"{family}{j}"
        for row in ledger(root / "probe.jsonl"):
            sources[row["address"]] = (root, row)
    if strata:
        from class_audit import verified

        folder = o / f"wide{j}"
        for r in verified(o, j, ledger(folder / "probe.jsonl")):
            sources[r["address"]] = (folder, r)
    if balanced or focus:
        import concentrated
        import stratified

        balanced_load = concentrated.load if focus else stratified.load

        base, wide, shape = balanced_load(o, j)
        if {int(r["address"]) for r in records} != {r["address"] for r in base + wide + shape}:
            raise ValueError("different proposal addresses")
        for r in base:
            sources[r["address"]] = (bank, r)
        for r in wide:
            sources[r["address"]] = (o / f"wide{j}", r)
    elif budget == 1200:
        from routed_grid import load

        routed = load(o, j)[0]
        if routed[1080:] != [
            r for tag in ("wide", "shape") for r in ledger(o / f"{tag}{j}/probe.jsonl")[:60]
        ]:
            raise ValueError("changed supplement")
        for r in routed[:1080]:
            sources[r["address"]] = (bank, r)
        expected = {r["address"] for r in routed}
        if strata:
            if shifted:
                from exposure import addresses
            else:
                from single import addresses

            expected = {r["address"] for r in routed[:1080]} | set(addresses(j))
            for tag in ("wide", "shape"):
                expected.update(r["address"] for r in ledger(o / f"{tag}{j}/probe.jsonl")[:24])
        if {int(r["address"]) for r in records} != expected:
            raise ValueError("different proposal addresses")
    times = []
    for record in records:
        i = int(record["address"])
        root, row = sources[i]
        stem = root / "native" / str(i)
        info = read(stem.with_suffix(".json"))
        with np.load(stem.with_suffix(".npz"), allow_pickle=False) as data:
            sha = hashlib.sha256(data["x"].tobytes() + data["y"].tobytes()).hexdigest()
        if (
            info["index"],
            info["seed"],
            info["source"],
            info["sha256"],
            row["sha256"],
            row["identity"],
            int(row["accepted"]),
        ) != (i, 3660000 + i, PIN, sha, sha, record["identity"], int(record["accepted"])):
            raise ValueError("unmatched upstream source")
        times.append(info["seconds"])
    return bool(
        len(set(r["address"] for r in records)) == budget
        and min(times) > 0
        and np.median(times) == elapsed
    )


def first_reserved(prefix):
    return {"concentrated": 24, "reduced": 32}.get(prefix, 12)


def assess(o, choice, blocks, planned, prefix="confirm", *, name="primary"):
    folder_tag = prefix
    if prefix in ("reduced", "paired"):
        prefix = "concentrated"
    budget = (
        1200 if prefix in ("routed", "single", "exposure", "balanced", "concentrated") else 2400
    )
    rows = []
    missing = []
    for j in blocks:
        d = result_directory(o, folder_tag, j)
        stats = read(d / "stats.json")
        if read(d / "choices.json")["policies"][name] != list(choice["primary"]):
            raise ValueError("different recipe")
        if name not in stats:
            missing.append(j)
            continue
        profile = stats[name]
        with (d / f"{name}-delivery.csv").open() as stream:
            records = list(csv.DictReader(stream))
        ids = [r["identity"] for r in records if int(r["delivered"])]
        if (
            len(records) != budget
            or len(ids) != len(set(ids))
            or len(ids) != profile["counts"]["delivered"]
        ):
            raise ValueError("unmatched delivery")
        pinned = verify_sources(
            o,
            j,
            records,
            profile["native_median_s"],
            budget=budget,
            strata=prefix
            in ("strata", "dense", "history", "single", "exposure", "balanced", "concentrated"),
            shifted=prefix in ("exposure", "balanced", "concentrated"),
            balanced=prefix == "balanced",
            focus=prefix == "concentrated",
        )
        selected = set(ids)
        dependent_masks = sum(
            r["identity"] in selected
            and r["operation"] == "masked"
            and r["features"]["missing"] > 0
            for r in ledger(o / f"shape{j}/probe.jsonl")
        )
        seeds = list(partition(j)[1])
        reports = [read(d / f"{s}.json")[name] for s in seeds]
        if any(
            profile[k] != v
            for k, v in gates(
                [profile["counts"]],
                reports,
                budget=budget,
                shifted=prefix in ("exposure", "balanced", "concentrated"),
            ).items()
        ):
            raise ValueError("inconsistent gates")
        for s in seeds:
            real = read(d / f"{s}-real20.json")
            meta = read(d / f"{s}-refined.json")
            if [len(real[t]) for t in ("classification", "regression")] != [17, 3]:
                raise ValueError("wrong feature audit")
            delta = {
                t: {key: r["hits"][name] - r["hits"]["baseline"] for key, r in task.items()}
                for t, task in real.items()
            }
            rows.append(
                dict(
                    block=j,
                    pinned=pinned,
                    seed=s,
                    synthetic=profile["pass"],
                    shares=profile["shares"] == [504, 96, 408],
                    delivered=len(ids),
                    attempts=len(records),
                    wide=profile["wide"],
                    narrow=profile["narrow"],
                    masked=profile["masked"],
                    dependent_masks=dependent_masks,
                    source_s=profile["native_median_s"],
                    california=delta["regression"]["california"],
                    house=delta["regression"]["house"],
                    classification=sum(delta["classification"].values()),
                    regression=sum(delta["regression"].values()),
                    cc18=meta[name]["CC18_classification"] - meta["native"]["CC18_classification"],
                    arena=sum(
                        meta[name][k] - meta["native"][k]
                        for k in ("TabArena_classification", "TabArena_regression")
                    ),
                )
            )
    if not rows:
        return dict(decision="HOLD", missing=missing, panels=[])
    avg = {
        k: mean(r[k] for r in rows)
        for k in ("california", "house", "classification", "regression", "cc18", "arena")
    }
    checks = dict(
        complete=len(rows) == 2 * planned and not missing,
        synthetic=choice["all_pass"] and choice["quality"] and all(r["synthetic"] for r in rows),
        shares=all(r["shares"] for r in rows),
        volume=all(r["delivered"] >= 1000 for r in rows),
        source=all(r["pinned"] for r in rows),
        speed=all(r["source_s"] <= 0.75 for r in rows),
        regression=min(avg["california"], avg["house"]) >= 0,
        real=avg["classification"] > 0 and avg["regression"] >= 0,
        metadata=min(avg["cc18"], avg["arena"]) > 0,
    )
    strict = dict(checks, volume=v5_volume(rows))
    return dict(
        decision=verdict(strict),
        fixed_delivery_screen=verdict(checks),
        fixed_delivery_volume=checks["volume"],
        v5_volume_and_shapes=strict["volume"],
        checks=strict,
        missing=missing,
        panels=rows,
        mean_delta=avg,
        scope=(
            f"{budget}-draw CPU screen only. Timing covers pinned upstream generation. "
            "The main decision requires 1200 draws and actual wide, narrow and "
            "feature-dependent masked deliveries. The fixed-delivery screen checks "
            "the 1000-delivery minimum alone for volume. Routing, I2, public API "
            "and learner checks are separate."
        ),
    )


def run(o, out, *, prefix="confirm"):
    if prefix in ("concentrated", "reduced"):
        if prefix == "reduced":
            from crossfit import freeze as fit_freeze

            choice = fit_freeze(o, reduced=True)
            if not choice["advance"]:
                raise ValueError("ineligible policy")
        else:
            from historical_grid import freeze as history_freeze

            choice = history_freeze(o, balanced=True)
        for j in range(12):
            folder = o / f"{prefix}-development{j}"
            if not (folder / "done").exists() or read(folder / "choices.json")["policies"][
                "primary"
            ] != list(choice["primary"]):
                raise ValueError("different development policy")
        stats = [
            read(o / f"{prefix}-development{j}/stats.json").get("primary", {}) for j in range(12)
        ]
        choice["all_pass"] = choice["all_pass"] and all(s.get("pass", False) for s in stats)
        choice["quality"] = choice["quality"] and all(
            s.get("et", 0) >= 0.90 and s.get("weak", 1) <= 0.03 for s in stats
        )
    elif prefix in ("history", "single", "exposure", "balanced"):
        from historical_grid import freeze as history_freeze

        choice = history_freeze(
            o, small=prefix == "single", shifted=prefix == "exposure", balanced=prefix == "balanced"
        )
    elif prefix == "dense":
        from dense import freeze as dense_freeze

        choice = dense_freeze(o)
    elif prefix == "strata":
        from class_audit import PILOT

        stats = []
        for j in range(12):
            folder = o / f"strata{j}"
            if read(folder / "choices.json")["policies"]["primary"] != list(PILOT):
                raise ValueError("different class pilot")
            stats.append(read(folder / "stats.json").get("primary", {}))
        choice = dict(
            primary=PILOT,
            all_pass=all(s.get("pass", False) for s in stats),
            quality=all(s.get("et", 0) >= 0.90 and s.get("weak", 1) <= 0.03 for s in stats),
        )
    elif prefix == "routed":
        from routed_lock import freeze as route_freeze

        choice = route_freeze(o)
    elif prefix == "weighted":
        from weight_lock import freeze

        choice = freeze(o)
    elif prefix == "confirm":
        choice = lock(o)
    else:
        raise ValueError("invalid comparison")
    seen = set()
    blocks = []
    first = first_reserved(prefix)
    for j in range(48):
        if j >= first and not (result_directory(o, prefix, j) / "done").exists():
            continue
        disjoint(seen, (o / f"bank{j}/hashes").read_text().splitlines(), SIZE)
        for tag in ["wide", "shape"]:
            disjoint(seen, [r["sha256"] for r in ledger(o / f"{tag}{j}/probe.jsonl")], 120)
        if j >= first:
            blocks.append(j)
    save(
        out,
        dict(
            primary=choice["primary"],
            blocks=blocks,
            distinct_sources=len(seen),
            six_reference=assess(o, choice, [j for j in blocks if j < first + 3], 3, prefix),
            full=assess(o, choice, blocks, 48 - first, prefix),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    mode = p.add_mutually_exclusive_group()
    p.set_defaults(prefix="confirm")
    for tag in (
        "weighted",
        "routed",
        "strata",
        "dense",
        "history",
        "single",
        "exposure",
        "balanced",
        "concentrated",
        "reduced",
    ):
        mode.add_argument("--" + tag, action="store_const", dest="prefix", const=tag)
    args = p.parse_args()
    run(args.root, args.out, prefix=args.prefix)
