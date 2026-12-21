"""Frozen-context monitoring of all 35 original window endpoints, plus step zero.

Take each local copy after verifying its paired checkpoint. This extra reporting
series runs off the paid host. It cannot change a training or promotion decision.
"""

import argparse
import csv
import json
from pathlib import Path

import torch
from graph_supply import checkpoint_store, dev_worker, on_track, review_rules

from . import plan, review


def points():
    result = [("A", 0, 0)]
    total = 0
    for stage in "ABC":
        count = 0
        for w in plan.selected(stage):
            count += w.count
            total += w.count
            result.append((stage, count, total))
    return result


def location(root, stage, cursor):
    return root / "curve" / f"{stage}-{cursor:07}" if cursor else root / "initial"


def extract(root, stage):
    """Freeze retained weights before the next download rotates any filenames."""
    src = root / stage
    idx = json.loads((src / "latest.json").read_bytes())
    files = []
    for slot in ("older", "previous", "current"):
        info = idx[slot]
        if not info or not info["cursor"]:
            continue
        state = checkpoint_store._load(src, previous=slot == "previous", older=slot == "older")
        cursor = state["cursor"]
        if not any((s, c) == (stage, cursor) for s, c, _ in points()):
            raise ValueError("unrecognized inspection point")
        if any(
            x["plan"]["stage"] != stage
            or x["plan"]["version"] != plan.VERSION
            or x["profile"] != plan.PROFILE
            for x in state["identity"].values()
        ):
            raise ValueError("unapproved checkpoint identity")
        path = review.snapshot(location(root, stage, cursor), stage, state)
        parent = path.with_name("source.json")
        identity = dict(
            cursor=cursor,
            stage=stage,
            step=state["step"],
            sha256=info["sha256"],
            snapshot=on_track.file_digest(path),
        )
        if parent.exists() and json.loads(parent.read_bytes()) != identity:
            raise ValueError("different source for the same curve point")
        on_track._commit(parent, identity)
        files.append(path)
    return files


def export(root, destination, *, complete=False):
    """Use one panel, both splits and a common 4096-label ceiling throughout."""
    rows = []
    for stage, cursor, total in points():
        folder = location(root, stage, cursor)
        result = folder / "A.json"
        if not result.is_file():
            if complete:
                raise ValueError(f"{stage} {cursor} not scored")
            continue
        record = json.loads(result.read_bytes())
        snapshot = folder / "init.pt"
        if on_track.file_digest(snapshot) != record["sha256"]:
            raise ValueError("different scored snapshot")
        payload = torch.load(snapshot, map_location="cpu", weights_only=True)
        if payload["stage"] != stage or record["weights"] != on_track.fingerprint(
            payload["states"]
        ):
            raise ValueError("unbound weights")
        if cursor:
            source = json.loads((folder / "source.json").read_bytes())
            if (source["stage"], source["cursor"], source["step"], source["snapshot"]) != (
                stage,
                cursor,
                payload["step"],
                record["sha256"],
            ):
                raise ValueError("inconsistent point receipt")
        scores = record["scores"]
        loss = review_rules.validate(scores, "A")
        by = scores["by_task"]
        rows.append(
            dict(
                tables=total,
                stage=stage,
                stage_tables=cursor,
                stage_updates=payload["step"],
                relative_loss=loss,
                **{f"{t}_{k}": v for t in review_rules.TASKS for k, v in by[t].items()},
                context_cap=scores["context_cap"],
                datasets=scores["datasets"],
                splits=scores["splits"],
                queries=scores["queries"],
                weights_sha256=record["weights"],
                snapshot_sha256=record["sha256"],
            )
        )
    if not rows:
        raise ValueError("no measurements")
    pending = destination.with_suffix(".pending")
    with pending.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(destination)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--tables", type=Path)
    parser.add_argument("--stage", choices=plan.TARGET)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--complete", action="store_true")
    parser.add_argument("--roc", action="store_true", help="add local ranking diagnostics")
    args = parser.parse_args()
    if args.stage:
        if not args.tables:
            parser.error("--tables is required to score weights")
        paths = extract(args.root, args.stage)
        if args.roc:
            from functools import partial

            from . import roc

            torch.set_num_threads(args.threads)
            callback = partial(roc.score, tables=args.tables)
        else:
            callback = dev_worker.LocalReviewer(args.tables, threads=args.threads)
        for path in paths:
            print(f"stage=point folder={path.parent.name}", flush=True)
            review.score(path, "A", callback)
    rows = export(args.root, args.root / "curve.csv", complete=args.complete)
    print(
        f"points={len(rows)} last={rows[-1]['tables']} loss={rows[-1]['relative_loss']:.6f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
