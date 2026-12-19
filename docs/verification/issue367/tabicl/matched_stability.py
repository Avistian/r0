"""Audit residual matching differences and the third sample after the synthetic seal."""

import argparse
import json
import math
import sys
from itertools import combinations
from pathlib import Path
from statistics import fmean, median

import contrast_probes as probes
import matched_freeze as freeze
import matched_supply as supply
import matched_trim as trim
import numpy as np
from context_study import TASKS
from encoding_study import save
from matched_table import sha
from official_reference import no_network


def last(samples):
    primary = probes.aggregate(samples)
    for observation in samples:
        loss, base = observation["loss"], observation["baseline"]
        expected = 1 - loss / base if base > 0 else None
        if (
            not math.isfinite(loss + base)
            or min(loss, base) < 0
            or observation["reduction"] != expected
        ):
            raise ValueError("unmatched reduction")
    value = samples[2]["reduction"]
    stump = samples[2]["split"]
    check = dict(
        reduction=value,
        both_useful=value is not None and 0.02 <= value <= 0.98,
        both_hard=value is not None and 0.02 <= value < 0.15,
        simple=stump is not None and stump >= 0.80,
    )
    return primary, check


def stability(samples):
    contrasts = [last(row) for row in samples]
    if not contrasts:
        raise ValueError("empty set of probes")
    shift = [
        b["reduction"] - a["reduction"]
        for a, b in contrasts
        if a["reduction"] is not None and b["reduction"] is not None
    ]
    third = [b["reduction"] for a, b in contrasts]
    result = dict(
        tables=len(samples),
        third_undefined=third.count(None),
        third_nonpositive=sum(v is not None and v <= 0 for v in third),
        median_absolute_shift=median(map(abs, shift)) if shift else None,
        median_shift=median(shift) if shift else None,
    )
    for field in ("both_useful", "both_hard", "simple"):
        selected = sum(a[field] for a, _ in contrasts)
        confirmed = sum(a[field] and b[field] for a, b in contrasts)
        result[field.removeprefix("both_")] = dict(
            selected=selected,
            third=sum(b[field] for _, b in contrasts),
            confirmed=confirmed,
            share=confirmed / selected if selected else None,
        )
    return result


def distance(first, second):
    a, b = first["obs"], second["obs"]
    if (
        a["effective"] != b["effective"]
        or a["classes"] != b["classes"]
        or bool(a["categorical"]) != bool(b["categorical"])
    ):
        raise ValueError("unmatched task or categorical presence")
    x, y = a["features"], b["features"]
    u, v = first["primary"]["reduction"], second["primary"]["reduction"]
    result = dict(
        log2_width=math.log2(y["width"] / x["width"]),
        categorical_fraction=b["categorical"] / y["width"] - a["categorical"] / x["width"],
        missing=y["missing"] - x["missing"],
        reduction=v - u if u is not None and v is not None else None,
    )
    if a["classes"] == 2:
        result["minority"] = (b["minority"] - a["minority"]) / 3072
    return result


def residuals(left, right):
    changed = [
        distance(a, b)
        for a, b in zip(left, right, strict=True)
        if a["obs"]["source_sha256"] != b["obs"]["source_sha256"]
    ]
    report = dict(changed=len(changed), fields={})
    for key in sorted({k for item in changed for k in item}):
        data = [item[key] for item in changed if item.get(key) is not None]
        if data:
            report["fields"][key] = dict(
                count=len(data),
                signed=fmean(data),
                absolute=fmean(map(abs, data)),
                p90_absolute=float(np.quantile(np.abs(data), 0.90)),
            )
    return report


def lookup(root, evidence):
    by_key = {}
    original = []
    for arm, proof in evidence.items():
        data, rows = trim.fresh_input(root, arm)
        if sha(data) != proof["bank"] or len(rows) != proof["positions"]:
            raise ValueError("changed synthetic candidate bank")
        if arm in trim.ARMS and trim.merge(root, arm, data, rows) != proof["trim"]:
            raise ValueError("changed constant removal")
        base = {}
        if "probes" in proof:
            raw = (root / f"probes-{arm}.jsonl").read_bytes()
            if sha(raw) != proof["probes"]:
                raise ValueError("changed split probes")
            base = {r["identity"]: r for r in map(json.loads, raw.splitlines()[1:])}
            if len(base) != len(rows):
                raise ValueError("missing probe")
            if arm == "fresh":
                original = list(base.values())
        for row in rows:
            for field in ("base", "variant"):
                entry = row.get(field)
                if entry is None or "rejected" in entry:
                    continue
                candidate = supply.option(arm, row, entry, base.get(row["original"]))
                probe = entry["probe"] if "probe" in entry else base[row["original"]]
                key = arm, row["original"], candidate.identity
                if key in by_key:
                    raise ValueError("duplicate observation")
                by_key[key] = candidate.quality, probe["samples"]
    if len(original) != 10000:
        raise ValueError("unknown original graph population")
    return original, by_key


def check(root, key):
    directory = root / "frozen"
    seal = freeze.read_seal(directory, key)
    original, probes_by_id = lookup(root, seal["inputs"]["inputs"])
    result = {
        "typed": {
            task: stability([p["samples"] for p in original if p["task"] == task]) for task in TASKS
        }
    }
    draws = {}
    for name in freeze.NAMES:
        draws[name] = freeze.read_draw(directory, seal, name)
        selected = {t: [] for t in TASKS}
        for item in draws[name][1]:
            obs = item["obs"]
            quality, samples = probes_by_id[item["arm"], item["original"], obs["identity"]]
            if quality != item["primary"]:
                raise ValueError("different primary probe during selection")
            selected[obs["effective"]].append(samples)
        result[name] = {t: stability(v) for t, v in selected.items()}
        profile = seal["populations"][name]["profile"]
        for task, checks in result[name].items():
            for kind in ("hard", "useful"):
                if checks[kind]["selected"] != profile["tasks"][task][kind]:
                    raise ValueError("selection counts differ from the seal")
        if result[name]["binary"]["simple"]["selected"] != profile["counts"]["simple"]:
            raise ValueError("simple tasks differ from the seal")
    freeze.verify_fixed(draws)
    matching = {
        f"{b}_minus_{a}": residuals(draws[a][1], draws[b][1])
        for a, b in combinations(freeze.design.MATCHED, 2)
    }
    return dict(
        diagnostic_only=True,
        split="third synthetic support sample",
        seal=key,
        stability=result,
        residuals=matching,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--seal", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    sys.addaudithook(no_network)
    save(args.out, check(args.root, args.seal))
