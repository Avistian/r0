"""Exercise context-only transforms and distinguish visible labels from withheld outcomes."""

import math
from dataclasses import replace

from single_views import MODES, change

from r0.modules.episodes import Episode, Feature, PredictorView, Row


def check(task, classes):
    labels = tuple(classes[i % len(classes)] if classes else float(i % 7) for i in range(45))
    features = (Feature("word", "categorical"), Feature("a", "continuous"))
    rows = tuple(Row(str(i), ((None, "c", "b", "a", "b")[i % 5], float(i % 23))) for i in range(45))
    queries = (Row("X", ("a", 101)), Row("Z", ("new", -2)), Row("N", (None, None)))
    view = PredictorView(
        task, features, rows, labels, queries, classes, "declared" if classes else None
    )
    for mode in MODES:
        changed = change(view, mode)
        alone = change(replace(view, queries=queries[:1]), mode)
        assert alone.context == changed.context
        assert alone.queries[0] == changed.queries[0]
        other = change(
            replace(view, queries=queries[:1] + (Row("ZZ", ("x", -999)),) + queries[1:]), mode
        )
        assert other.context == changed.context
        assert other.queries[0] == changed.queries[0]
        reverse = change(
            replace(view, context=rows[::-1], context_targets=labels[::-1], queries=queries[::-1]),
            mode,
        )
        assert reverse.context == changed.context[::-1]
        assert reverse.queries == changed.queries[::-1]
        for i in (0, 1, 7, 23):
            flipped = list(labels)
            flipped[i] = classes[(i + 1) % len(classes)] if classes else -2980.0
            edited = change(replace(view, context_targets=tuple(flipped)), mode)
            assert edited.context[i] == changed.context[i]
        if mode == "ranks":
            assert changed.features == view.features
            assert changed.queries[0].values[1] > 2
            assert changed.queries[2].values[1] is None
            assert changed.context[0].values[1] == changed.context[23].values[1]
        else:
            index = 1 if len(classes) == 2 else 0
            y = [float(c == classes[index]) if classes else c for c in labels]
            for i, row in enumerate(view.context + view.queries):
                values = [
                    y[j]
                    for j, r in enumerate(view.context)
                    if i != j and row.values[0] == r.values[0]
                ]
                rest = [y[j] for j in range(len(rows)) if i != j]
                expected = (sum(values) + 10 * (sum(rest) / len(rest))) / (len(values) + 10)
                assert math.isclose(
                    (changed.context + changed.queries)[i].values[2], expected, rel_tol=1e-14
                )
        episode = Episode(
            "task",
            "a",
            task,
            features,
            rows,
            labels,
            queries,
            labels[:3],
            classes,
            view.class_provenance,
        )
        try:
            change(episode, mode)
        except ValueError:
            continue
        raise AssertionError("an episode with query outcomes was accepted")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification needs Python assertions")
    for kind, levels in (
        ("binary", ("x", "y")),
        ("multiclass", ("p", "o", "e")),
        ("regression", ()),
    ):
        check(kind, levels)
        print(kind, "passed")
