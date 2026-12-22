"""Pair both final specialists on the same development questions at three context caps.

Run locally after closing both training ledgers. Reuse earlier scores only for
identical episodes with the same model fingerprint. Keep split identities private.
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from comparison_lesson import csv_rows
from graph_supply import dev_panel, dev_worker, on_track, review_rules
from nested_contexts import CAPS, IDENTITY, reduce_points, source
from reference_export import COUNTS
from rehearsal import curve, paired, scorecard


def check(scores, reference):
    """Match the independently recorded transfer grid, including the length subgroups."""
    measured = dict(
        loss=scores["loss"],
        at_cap=scores["full_length_relative_loss"],
        under_cap=scores["short_length_relative_loss"],
        regression_r2=scores["by_task"]["regression"]["r2"],
        **{t: row["relative_loss"] for t, row in scores["by_task"].items()},
    )
    if scores["panel"] != reference["panel"] or any(
        not math.isclose(x, float(reference[k]), rel_tol=1e-6, abs_tol=1e-7)
        for k, x in measured.items()
    ):
        raise ValueError("different transfer grid")


def effects(first, second, control, rising):
    """Use one paired dataset resample for the difference between two differences.

    Delta(long) - delta(short) = (rising long + control short) -
    (control long + rising short). The two sums keep the paired loss inputs
    nonnegative. They have no standalone interpretation as model scores.
    """
    base = []
    end = []
    added = set()
    for a, b, x, y in zip(first, second, control, rising, strict=True):
        if any(a[k] != b[k] or x[k] != y[k] for k in IDENTITY) or any(
            x[k] != a[k] for k in ("number", "task", "split", "questions")
        ):
            raise ValueError("unmatched models or questions")
        if (
            x["context"] < a["context"]
            or str(a["context"]) not in a["support"]
            or str(x["context"]) not in x["support"]
            or not a["support"].items() <= x["support"].items()
        ):
            raise ValueError("support prefix mismatch")
        if a["context"] < x["context"]:
            added.add(a["number"])
        elif any(
            p[k] != q[k]
            for p, q in ((a, x), (b, y))
            for k in ("identity", "relative_loss", "constant_loss")
        ):
            raise ValueError("different scores for an unchanged episode")
        tags = {k: x[k] for k in ("number", "task", "split", "identity")}
        base.append(dict(**tags, relative_loss=x["relative_loss"] + b["relative_loss"]))
        end.append(dict(**tags, relative_loss=y["relative_loss"] + a["relative_loss"]))
    return dict(
        added=len(added),
        gap=paired.contrast(control, rising),
        shift=paired.contrast(base, end),
    )


def cache(folder, meta, private, expected):
    if private["model"] != meta:
        raise ValueError("different nested model")
    reduce_points(private["rows"], expected)
    known = {q["identity"]: q for q in scorecard.details(folder, meta["snapshot"])}
    for q in private["rows"]:
        if q["context"] == CAPS[0]:
            saved = known[q["identity"]]
            if any(
                saved[k] != q[k] for k in ("number", "task", "split", "relative_loss", "log_loss")
            ):
                raise ValueError("different nested observation")
        else:
            known[q["identity"]] = q
    return known


def repeat(tables, heads, known):
    """Read immutable sources. Cache using the digest of the ordered context and queries."""
    start = time.monotonic()
    fresh = 0
    for scope in "ABC":
        rows = []
        for i, k, e in dev_panel.episodes(tables, scope):
            view = e.predictor_view()
            common = dict(
                number=i,
                task=view.task_type,
                split=k,
                identity=e.episode_id,
                context=view.context_count,
            )
            support = {
                str(n): review_rules.digest([r.id for r in view.context[:n]])
                for n in {min(cap, view.context_count) for cap in CAPS}
            }
            questions = review_rules.digest([i, view.query_ids, view.classes])
            if e.episode_id not in known:
                if scope == "A" or view.context_count == CAPS[-1]:
                    raise ValueError("missing prior episode")
                raw = dev_panel.predict(heads[bool(view.classes)], view)
                metrics = dev_panel.metrics(
                    view.context_targets, view.classes, e.query_targets, raw
                )
                known[e.episode_id] = dict(
                    **common, support=support, questions=questions, **metrics
                )
                fresh += 1
                print(
                    f"scope={scope} evaluated={fresh} seconds={time.monotonic() - start:.1f}",
                    flush=True,
                )
            saved = known[e.episode_id]
            if any(saved[f] != v for f, v in common.items()) or (
                "questions" in saved
                and (saved["questions"] != questions or saved["support"] != support)
            ):
                raise ValueError("unmatched source episode")
            rows.append(dict(saved, support=support, questions=questions))
        yield scope, rows


def verify(meta, summary, groups):
    manifest = json.loads((summary / "summary.json").read_bytes())["files"]
    transfer = csv_rows(summary, manifest, "transfer")
    if set(groups) != set("ABC"):
        raise ValueError("incomplete context grid")
    for scope in "ABC":
        [ref] = [r for r in transfer if r["stage"] == "C" and r["scope"] == scope]
        if meta["weights"] != ref["weights"]:
            raise ValueError("changed final model")
        check(dev_panel.summarize(groups[scope], scope), ref)
    effects(groups["A"], groups["A"], groups["B"], groups["B"])
    effects(groups["B"], groups["B"], groups["C"], groups["C"])


def measure(arm, root, summary, tables, nested):
    meta, expected = source(arm, summary)
    folder = curve.location(root, "C", COUNTS[arm][-1])
    heads = dev_worker.restore(folder / "init.pt", meta["snapshot"])
    states = {name: heads[k].state_dict() for k, name in on_track.HEADS.items()}
    if on_track.fingerprint(states) != meta["weights"]:
        raise ValueError("unmatched model")
    known = cache(folder, meta, json.loads(nested.read_bytes()), expected)
    groups = dict(repeat(tables, heads, known))
    verify(meta, summary, groups)
    return dict(model=meta, groups=groups)


def report(left, right, control, rising):
    data = {}
    models = {}
    for arm, summary, path in (("control", left, control), ("rising", right, rising)):
        models[arm], _ = source(arm, summary)
        record = json.loads(path.read_bytes())
        if record["model"] != models[arm]:
            raise ValueError("different checkpoints")
        data[arm] = record["groups"]
        verify(models[arm], summary, data[arm])
    first, second = data["control"], data["rising"]
    comparisons = {s: effects(first["A"], second["A"], first[s], second[s]) for s in "ABC"}
    return dict(split="development", datasets=48, models=models, caps=comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    collect = sub.add_parser("measure")
    collect.add_argument("--arm", choices=COUNTS, required=True)
    collect.add_argument("--threads", type=int, choices=range(1, 13), default=4)
    for p, names in (
        (collect, "root summary tables nested"),
        (sub.add_parser("report"), "control rising left right"),
    ):
        for k in (names + " out").split():
            p.add_argument("--" + k, type=Path, required=True)
    args = vars(parser.parse_args())
    out = args.pop("out")
    if args.pop("action") == "measure":
        torch.set_num_threads(args.pop("threads"))
        value = measure(**args)
    else:
        value = report(**args)
    with out.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
