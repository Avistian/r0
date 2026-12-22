"""Local-only monitor diagnostics from the gate's predictions, with no second pass."""

import json

from graph_supply import dev_worker, on_track, review_rules

from . import roc, scorecard


class Reviewer(dev_worker.LocalReviewer):
    module = "rehearsal.dev_metrics"


def score(tables, snapshot, sha, scope):
    detail = []
    ranks = {k: [] for k in roc.TASKS}

    def observe(row, view, truth, prediction):
        extra = scorecard.diagnostics(view.context_targets, view.classes, truth, prediction)
        detail.append(dict(**row, **extra))
        if view.classes:
            values = roc.rank(view.classes, truth, prediction)
            ranks[row["task"]].append(dict(number=row["number"], values=values))

    receipt = dev_worker.score(tables, snapshot, sha, scope, observe=observe)
    summary = scorecard.aggregate(detail)
    for task, rows in ranks.items():
        stats = roc.pool(rows)
        summary[task + "_auc"] = stats["auc"]
        summary[task + "_undefined_classes"] = stats["undefined_classes"]
    return dict(**receipt, diagnostics=summary)


def display(item, *, cached=False, baseline=None):
    def fields(keys):
        for key in keys:
            if key not in item:
                continue
            value = item[key]
            if value is None:
                value = "na"
            if isinstance(value, float):
                value = f"{value:.5f}"
            yield f"{key}={value}"

    identity = ("phase", "scope", "step")
    headline = (
        *identity,
        "datasets",
        "context_cap",
        "splits",
        "skill",
        "binary_auc",
        "multiclass_auc",
        "r2",
        "minority_recall",
        "relative_loss",
        "seconds",
    )
    extra = [k for k in item if k not in (*headline, "sha256", "panel")]
    delta = ""
    if baseline and "skill" in item and "skill" in baseline:
        delta = (
            f" skill_delta={item['skill'] - baseline['skill']:+.5f}"
            f" skill_baseline_step={baseline['step']}"
        )
    print(
        "stage=validation source=development "
        + " ".join(fields(headline))
        + delta
        + f" cached={cached}",
        flush=True,
    )
    print("stage=validation_detail " + " ".join(fields([*identity, *extra])), flush=True)


class Curve:
    """Bind optional, purely descriptive diagnostics to each validated score file."""

    def __init__(self, folder, stage, checkpoint):
        self.path = folder / (checkpoint + ".curve.json")
        self.checkpoint = checkpoint
        self.stage = stage
        self.rows = {}
        self.baselines = {}
        self.printed = False

    def add(self, request, receipt, detail, *, cached=False):
        data = receipt["scores"]
        scope = data["scope"]
        sha = request["sha256"]
        file = self.path.parent / f"{sha}-{scope}.metrics.json"
        if file.is_symlink() or self.path.is_symlink() or sha != receipt["sha256"]:
            raise ValueError("unsafe reporting destination or different weights")
        identity = review_rules.digest(receipt)
        if file.is_file():
            saved = json.loads(file.read_bytes())
            if saved["receipt"] != identity or saved["digest"] != review_rules.digest(
                saved["data"]
            ):
                raise ValueError("different development metrics or score receipt")
            detail = saved["data"]
        elif detail is not None:
            on_track._commit(
                file, dict(receipt=identity, data=detail, digest=review_rules.digest(detail))
            )
        tasks = data["by_task"]
        row = dict(
            phase=self.stage,
            scope=scope,
            step=request["step"],
            sha256=sha,
            panel=data.get("panel"),
            context_cap=data["context_cap"],
            datasets=data["datasets"],
            splits=data["splits"],
            relative_loss=data["loss"],
            **(detail or {}),
            **{
                task + "_" + k: v
                for task in roc.TASKS
                for k, v in tasks[task].items()
                if k in ("normalized_accuracy", "log_loss")
            },
            rmse=tasks["regression"]["rmse"],
            r2=tasks["regression"]["r2"],
            full_length_relative_loss=data.get("full_length_relative_loss"),
            seconds=data["seconds"],
        )
        key = request["step"], scope
        if self.rows.get(key) == row:
            return
        self.rows[key] = row
        baseline = self.baselines.setdefault(scope, row)
        if not cached:
            display(row, baseline=baseline)
            self.printed = True
            self.save()

    def save(self):
        on_track._commit(
            self.path, dict(checkpoint=self.checkpoint, reviews=list(self.rows.values()))
        )

    def finish(self):
        if not self.printed and self.rows:
            latest = next(reversed(self.rows.values()))
            display(latest, cached=True, baseline=self.baselines[latest["scope"]])
        self.save()


if __name__ == "__main__":
    dev_worker.main(score)
