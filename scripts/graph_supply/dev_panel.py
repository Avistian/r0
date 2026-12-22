"""Only the operator's offline evaluator imports the 48 local development tables."""

import hashlib
import math
import time
from collections import Counter
from statistics import fmean

import numpy as np
import torch
from mixture367.evaluate_arena import PANEL

from r0.modules import comparison, model

from .review_rules import CAPS, PANELS, QUERIES, SPLITS, TASKS, VERSION, digest

SOURCES = "7c23f4ed6ba5fe6791aefbcdecbff14d888973b0f669129c761e0461aae8eaef"


def descriptors(scope):
    if scope not in CAPS:
        raise ValueError("unapproved monitoring scope")
    specs = comparison.arena_panel(PANEL)
    if len(specs) != 48 or len({s.did for s in specs}) != 48:
        raise ValueError("incomplete development panel")
    if scope == "fast":
        # Pick by metadata alone. No targets, errors or model predictions enter membership.
        selected = set()
        for task in TASKS:
            by_size = sorted(
                (s.rows, s.did) for s in specs if s.task == task and s.predictors <= 64
            )
            for i in (0, len(by_size) // 2, -1):
                selected.add(by_size[i][1])
        if len(selected) != 9:
            raise ValueError("need three development datasets per task")
        return [(i, s) for i, s in enumerate(specs, 1) if s.did in selected]
    return list(enumerate(specs, 1))


def sources(root):
    """Authenticate before deserializing. No directory discovery or arbitrary panel path."""
    items = {}
    for _, spec in descriptors("A"):
        path = root / f"{spec.did}.parquet"
        if path.is_symlink() or not path.is_file():
            raise ValueError("missing development source")
        with path.open("rb") as f:
            items[spec.did] = hashlib.file_digest(f, "sha256").hexdigest()
    if digest(list(items.items())) != SOURCES:
        raise ValueError("unapproved development inputs")
    return items


def episodes(root, scope):
    files = sources(root)
    for i, spec in descriptors(scope):
        prior = set()
        for split in SPLITS:
            e = comparison.arena_monitor(
                root,
                spec,
                context_cap=CAPS[scope],
                split=split,
                expected_sha256=files[spec.did],
                query_rng=np.random.default_rng([35081, spec.did]),
                support_rng=np.random.default_rng([35082, spec.did, split]),
            ).episode
            q = {row.id for row in e.queries}
            if len(q) != QUERIES or q & prior or q.intersection(row.id for row in e.context):
                raise ValueError("overlapping or incomplete evaluation queries")
            prior.update(q)
            yield i, split, e


@torch.inference_mode()
def predict(net, view):
    """Rank using context only. Return logits in class order or point estimates in target units."""
    if net.training or net.config.encoding != "rank" or not net.config.v2_layout:
        raise ValueError("expected an offline v2 predictor in evaluation mode")
    packed = model.pack_monitor(view)
    c = view.context_count
    values = model.rank_values(packed)[None]
    support = packed.targets.reshape(1, c)
    # Tile the independent axes only. Never split the labeled attention keys.
    schedule = model.TableSchedule(
        columns=max(1, min(64, 250000 // view.row_count)),
        rows=256,
        recompute=False,
        pooled=True,
        packed=True,
        compact_queries=True,
    )
    raw = net.forward_prepared_tables(values, support, schedule=schedule)[0].double()
    if not raw.isfinite().all() or len(raw) != len(view.queries):
        raise ValueError("invalid development predictions")
    if view.classes:
        return raw[:, : len(view.classes)].numpy()
    return (raw.mean(-1) * packed.scale + packed.location).numpy()


def metrics(context, classes, truth, prediction):
    """Chance-correct accuracy uses uniform guessing. Loss is relative to a context constant."""
    x = np.asarray(prediction, dtype=np.float64)
    if not np.isfinite(x).all() or not len(context) or not len(truth):
        raise ValueError("invalid development inputs")
    if classes:
        k = len(classes)
        if k < 2 or x.shape != (len(truth), k) or set(classes) != set(context):
            raise ValueError("unknown label or incorrect prediction shape")
        targets = [classes.index(t) for t in truth]
        log_prob = x - np.logaddexp.reduce(x, axis=1, keepdims=True)
        loss = float(-log_prob[np.arange(len(targets)), targets].mean())
        prior = np.array([context.count(c) for c in classes]) / len(context)
        base = float(-np.log(prior[targets]).mean())
        accuracy = float((x.argmax(1) == targets).mean())
        scores = dict(
            log_loss=loss, accuracy=accuracy, normalized_accuracy=(k * accuracy - 1) / (k - 1)
        )
    else:
        y = np.asarray(truth, dtype=np.float64)
        if x.shape != y.shape or x.ndim != 1 or not np.isfinite(y).all() or y.var() <= 0:
            raise ValueError("R-squared requires varying finite query values")
        mse = float(np.mean((x - y) ** 2))
        loss = math.sqrt(mse)
        base = math.sqrt(float(np.mean((np.mean(context, dtype=np.float64) - y) ** 2)))
        scores = dict(rmse=loss, r2=1 - mse / float(y.var()))
    if not 0 < base < math.inf or not all(math.isfinite(v) for v in scores.values()):
        raise ValueError("undefined dev loss")
    return dict(**scores, constant_loss=base, relative_loss=loss / base)


def summarize(rows, scope):
    specs = descriptors(scope)
    expected = [
        (i, s.task, split, min(CAPS[scope], s.rows - QUERIES)) for i, s in specs for split in SPLITS
    ]
    if [(r["number"], r["task"], r["split"], r["context"]) for r in rows] != expected:
        raise ValueError("changed or incomplete monitoring grid")
    keys = [(r["number"], r["split"], r["identity"]) for r in rows]
    if len({r["identity"] for r in rows}) != len(rows):
        raise ValueError("repeated development split")
    if digest([VERSION, scope, keys]) != PANELS[scope]:
        raise ValueError("unapproved development splits")
    for r in rows:
        loss = r["rmse" if r["task"] == "regression" else "log_loss"]
        if not (
            0 <= loss < math.inf
            and 0 < r["constant_loss"] < math.inf
            and r["relative_loss"] == loss / r["constant_loss"]
        ):
            raise ValueError("invalid normalized development loss")
    tasks = {}
    for task in TASKS:
        group = [r for r in rows if r["task"] == task]
        fields = ("rmse", "r2") if task == "regression" else ("log_loss", "normalized_accuracy")
        tasks[task] = {k: fmean(r[k] for r in group) for k in ("relative_loss", *fields)}
    full = [r for r in rows if r["context"] == CAPS[scope]]
    lengths = {}
    if scope != "fast":
        lengths["short_length_relative_loss"] = fmean(
            r["relative_loss"] for r in rows if r["context"] < CAPS[scope]
        )
    loss = fmean(m["relative_loss"] for m in tasks.values())
    if not 0 <= loss < math.inf or not all(
        math.isfinite(x) for m in tasks.values() for x in m.values()
    ):
        raise ValueError("nonfinite development loss")
    return dict(
        version=VERSION,
        scope=scope,
        panel=digest([VERSION, scope, keys]),
        datasets=len(specs),
        splits=len(SPLITS),
        queries=QUERIES,
        context_cap=CAPS[scope],
        min_context=min(x[3] for x in expected),
        full_length=dict(Counter(r["task"] for r in full if r["split"] == 0)),
        full_length_relative_loss=fmean(r["relative_loss"] for r in full) if full else None,
        by_task=tasks,
        **lengths,
        loss=loss,
    )


def evaluate(root, heads, scope, *, emit=None, observe=None):
    """One local prediction per split. Return only aggregate metrics and split fingerprints."""
    if set(heads) != {False, True}:
        raise ValueError("need both specialists")
    started = time.monotonic()
    rows = []
    for i, split, episode in episodes(root, scope):
        view = episode.predictor_view()
        if observe is not None and emit:
            emit(
                stage="validation",
                source="development",
                scope=scope,
                dataset=i,
                split=split,
                context=view.context_count,
                status="predicting",
            )
        values = predict(heads[bool(view.classes)], view)
        scores = metrics(view.context_targets, view.classes, episode.query_targets, values)
        rows.append(
            dict(
                number=i,
                task=view.task_type,
                split=split,
                context=view.context_count,
                identity=episode.episode_id,
                **scores,
            )
        )
        if observe is not None:
            observe(rows[-1], view, episode.query_targets, values)
        if emit and split == 1:
            emit(
                stage="validation",
                scope=scope,
                datasets=len(rows) // 2,
                seconds=round(time.monotonic() - started, 3),
            )
    return dict(**summarize(rows, scope), seconds=time.monotonic() - started, rows=rows)
