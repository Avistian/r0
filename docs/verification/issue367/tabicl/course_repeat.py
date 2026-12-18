"""Audit the new selection and its optional two-seed follow-up. Requires only NumPy."""

import argparse
import csv
import hashlib
import io
import json
from itertools import combinations
from pathlib import Path

import course_replay as replay
import matched_catalog as catalog
import numpy as np


def ranking(grid):
    return sorted(
        (k for k in grid if not grid[k]["violations"]),
        key=lambda k: (-grid[k]["score"], k),
    )


def compare_grid(raw, original, summary):
    if hashlib.sha256(raw).hexdigest() != summary["grid_sha256"]:
        raise ValueError("unexpected context grid digest")
    grid = catalog.checked_rows(raw)
    sensitivity = catalog.sensitivity(grid)
    before, after = ranking(original), ranking(grid)
    key = before[0]
    if (
        len(after) != summary["eligible"]
        or key != summary["originally_selected"]
        or original[key]["score"] != summary["original_score"]
        or grid[key]["score"] != summary["replay_score"]
        or grid[key]["violations"] != summary["replay_violations"]
        or (after.index(key) + 1 if key in after else None) != summary["replay_rank"]
        or [dict(key=k, score=grid[k]["score"]) for k in after[:5]] != summary["leaders"]
    ):
        raise ValueError("inconsistent ranking of the context-only replay")
    common = [k for k in before if k in after]
    return dict(
        sensitivity=sensitivity,
        common=len(common),
        pairs_compared=len(common) * (len(common) - 1) // 2,
        pairs_reversed=sum(after.index(a) > after.index(b) for a, b in combinations(common, 2)),
        top_five_shared=len(set(before[:5]) & set(after[:5])),
        mean_abs_score_change=float(
            np.mean([abs(grid[k]["score"] - original[k]["score"]) for k in grid])
        ),
    )


def estimate(tasks, difference):
    means = {t: difference[tasks == t].mean(0) for t in replay.TASKS}
    per_seed = np.mean(list(means.values()), axis=0)
    _, trials = replay.replicates(tasks, difference)
    return dict(
        gain=float(per_seed.mean()),
        per_seed=per_seed.tolist(),
        task={k: v.tolist() for k, v in means.items()},
        task_intervals={
            t: np.quantile(trials[:, i].mean(1), (0.025, 0.975)).tolist()
            for i, t in enumerate(replay.TASKS)
        },
        wins_each_seed=(difference > 0).sum(axis=0).tolist(),
        wins_every_seed=int(np.all(difference > 0, axis=1).sum()),
        interval=np.quantile(trials.mean((1, 2)), (0.025, 0.975)).tolist(),
    )


def compare_errors(first, second, name):
    names, tasks, _, scores = replay.errors(first)
    data = list(csv.reader(io.StringIO(second.decode("ascii")), strict=True))
    if (
        tuple(names) != replay.NAMES
        or name not in ("search", "blend", "more", "pair")
        or len(data) != 49
        or data[0] != ["number", "task", "repeat_a", "repeat_b"]
        or any(len(row) != 4 or row[:2] != [str(i + 1), tasks[i]] for i, row in enumerate(data[1:]))
    ):
        raise ValueError("unexpected repeat rows or seed order")
    errors = np.asarray([row[2:] for row in data[1:]], dtype=float)
    if not np.isfinite(errors).all() or errors.min() < 0:
        raise ValueError("invalid repeat losses")
    primary = list(csv.reader(io.StringIO(first.decode("ascii")), strict=True))
    base = np.asarray([[row[2]] for row in primary[1:]], dtype=float)
    total = base + errors
    if not np.isfinite(total).all():
        raise ValueError("repeat errors outside supported range")
    skill = np.divide(base - errors, total, out=np.zeros_like(total), where=total > 0)
    vs_control = estimate(tasks, skill - scores[:, names.index("10000")])
    below = [k for k, v in vs_control["task"].items() if np.mean(v) < -0.02 - 1e-14]
    return dict(
        final=estimate(tasks, skill),
        vs_control=vs_control,
        vs_original=estimate(tasks, skill - scores[:, names.index(name)]),
        below_guard=below,
        repeated_direction=not below and min(vs_control["per_seed"]) > 0,
    )


def confirm(result, measured):
    for field in ("below_guard", "repeated_direction"):
        if result[field] != measured["followup"][field]:
            raise ValueError("different repeat conclusion")
    for group in ("final", "vs_control", "vs_original"):
        record = measured["final"] if group == "final" else measured["followup"][group]
        for field in ("gain", "interval", "per_seed"):
            np.testing.assert_allclose(result[group][field], record[field], rtol=0, atol=1e-12)
        for field in ("wins_each_seed", "wins_every_seed"):
            if result[group][field] != record[field]:
                raise ValueError("different repeat dataset counts")
        for t in replay.TASKS:
            np.testing.assert_allclose(
                result[group]["task"][t], record["task"][t], rtol=0, atol=1e-12
            )
            np.testing.assert_allclose(
                result[group]["task_intervals"][t], record["task_intervals"][t], rtol=0, atol=1e-12
            )


def verified(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"unexpected digest for {path.name}")
    return data


def check_choice(result, recorded, info, grid, index):
    choice = result["choice"]
    if (
        choice not in ("search", "blend", "more", "pair")
        or recorded["carry_forward"] != choice
        or set(result["ranking"]) != set(replay.NAMES)
        or recorded["ranking"] != result["ranking"]
    ):
        raise ValueError("unexpected primary choice")
    if choice == "search":
        entry = grid[info["search"]["originally_selected"]]
        if entry["violations"] or entry["index_sha256"] != index:
            raise ValueError("different index for the original search policy")


def check_link(primary, expected, study, info, overlap):
    """Keep the original policy and panel fixed even if the second grid changes rank."""
    choice = primary["decision"]["carry_forward"]
    if (
        study["primary_sha256"] != expected
        or study["selected"] != choice
        or study["original_seal"] != primary["seal"]
        or study["panel_sha256"] != primary["panel_sha256"]
        or study["seeds"] != primary["seeds"]
        or study["split"] != primary["split"]
        or study["split"] != "development"
        or not study["diagnostic_only"]
        or not primary["diagnostic_only"]
    ):
        raise ValueError("different primary study, panel, seeds or policy")
    search = info["search"]
    if choice == "search" and search["leaders"][0]["key"] != search["originally_selected"]:
        choice = "original_policy"
    if (
        info["overlap"][choice] != overlap
        or overlap["same_position"] == 10000
        or not 0 <= overlap["same_position"] <= overlap["files"] <= overlap["sources"] <= 10000
    ):
        raise ValueError("different overlap with the original draw")
    return overlap


def load_grid(folder, digest, original=None):
    info = json.loads(verified(folder / "context-replay.json", digest))
    if original is None:
        original = catalog.read_export(folder.parent / "catalog", info["original_seal"])
    if info["original_seal"] != original["sha256"] or not info["diagnostic_only"]:
        raise ValueError("different original recipe catalog")
    raw = b"".join((folder / name).read_bytes() for name in catalog.parts())
    result = compare_grid(raw, original["rows"], info["search"])
    return info, catalog.checked_rows(raw), result, original["decision"]["populations"]


def load_pair(folder, digest, grid, study, primary, expected, errors):
    info, rows, result, initial = grid
    choice = primary["decision"]["carry_forward"]
    selection = json.loads(verified(folder / "selection.json", study["repeat_sha256"]))
    overlap = check_link(primary, expected, study, info, selection["overlap"])
    if (
        selection["primary_sha256"] != study["primary_sha256"]
        or selection["errors_sha256"] != primary["errors_sha256"]
        or selection["replay_sha256"] != digest
        or info["original_seal"] != primary["seal"]
        or selection["source_seal"] != primary["seal"]
        or {choice + "-repeat"} != set(selection["populations"])
    ):
        raise ValueError("wrong repeat, population or original decision")
    first = verified(errors, primary["errors_sha256"])
    index = selection["populations"][choice + "-repeat"]["index_sha256"]
    if (
        selection["prior_index"] != initial[choice]["index_sha256"]
        or selection["prior_index"] == index
    ):
        raise ValueError("expected a changed index relative to the original policy")
    check_choice(replay.analyze(first), primary["decision"], info, rows, index)
    publication = json.loads((folder / "verification.json").read_bytes())
    if (
        publication["seal"] != study["repeat_sha256"]
        or publication["populations"][choice + "-repeat"]["index_sha256"] != index
    ):
        raise ValueError("different publication or index")
    second = verified(folder / "repeat-errors.csv", study["errors_sha256"])
    scores = compare_errors(first, second, choice)
    confirm(scores, study)
    ordered = ranking(rows)
    return dict(
        selected=choice,
        overlap=overlap,
        comparison=result,
        scores=scores,
        grid={
            name: dict(
                score=row["score"], rank=ordered.index(name) + 1 if name in ordered else None
            )
            for name, row in rows.items()
        },
    )


def run(folder, digest, measured=None):
    grid = load_grid(folder, digest)
    print("Selected with context-only randomness", grid[2]["sensitivity"]["selected"])
    print("Number of shared top-five policies", grid[2]["top_five_shared"])
    if measured is None:
        return
    study = json.loads(verified(folder / "repeat-results.json", measured))
    expected = study["primary_sha256"]
    primary = json.loads(verified(folder.parent / "matched-scores.json", expected))
    pair = load_pair(folder, digest, grid, study, primary, expected, folder / "errors.csv")
    print("Original choice", pair["selected"])
    scores = pair["scores"]
    for k in ("final", "vs_control", "vs_original"):
        print(k, scores[k]["gain"], scores[k]["interval"])
    print("Repeated direction on both seeds with task guard", scores["repeated_direction"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context-sha256", required=True)
    parser.add_argument("--results-sha256")
    args = parser.parse_args()
    run(Path(__file__).resolve().parent, args.context_sha256, args.results_sha256)
