"""Known-answer and refusal checks for the new-data comparison using invented effects."""

import csv
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import context_results as old
import numpy as np
import scale_results as fresh
from view_comparisons import DOC, FIRST, LETTERS, TASKS, comparison, read, summarize


def assert_close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


def check_rule():
    # Every rule is necessary. A tiny gain, one bad seed or one bad task must fail.
    tasks = np.array([group for group, n in zip(TASKS, (29, 7, 12), strict=True) for _ in range(n)])
    start = np.zeros((48, 2))
    fixed = start + 0.001
    varied = start + 0.004
    nf = start + 0.008
    nv = start + 0.016
    scores = dict(original=start, fixed=fixed, varied=varied, new_fixed=nf, new_varied=nv)
    long = np.zeros(48, dtype=bool)
    for task, count in zip(TASKS, (20, 2, 7), strict=True):
        long[np.nonzero(tasks == task)[0][:count]] = True

    def choose(**updates):
        return fresh.decision(tasks, long, dict(scores, **updates))

    result = choose()
    assert result["preference"] == "new_varied"
    assert result["passing"] == ["new_fixed", "new_varied"]
    assert_close(result["interaction"]["gain"], 0.005)
    assert_close(result["interaction"]["long"], 0.005)
    main = result["comparisons"]["new_fixed_minus_fixed"]
    assert_close(main["gain"], 0.007)
    assert_close(main["interval"], [0.007, 0.007])
    assert main["wins_both"] == 48
    assert choose(new_varied=nf + 0.0049)["preference"] == "new_fixed"
    assert choose(new_fixed=fixed, new_varied=varied)["preference"] == "original"
    for change in (
        np.tile([0.03, -0.001], (48, 1)),
        np.tile(np.where(np.arange(48) % 2, 0.080, -0.065)[:, None], (1, 2)),
        np.where((tasks == "regression")[:, None], -0.021, 0.02),
    ):
        result = choose(new_fixed=fixed + change, new_varied=varied)
        assert not result["comparisons"]["new_fixed_minus_fixed"]["supported"]
        assert result["preference"] == "original"

    # One partial pair cannot be scored, a full Fixed-only outcome keeps the adjustment.
    result = fresh.decision(tasks, long, {k: v for k, v in scores.items() if k != "new_varied"})
    assert result["preference"] == "new_fixed"
    assert result["interaction"] is None
    assert result["unavailable"] == ["new_varied"]
    try:
        choose(new_varied=nv[:, :1])
    except ValueError as exc:
        if "incomplete" not in str(exc):
            raise
    else:
        raise AssertionError("an unpaired seed was scored")
    secondary = result["comparisons"]["new_fixed_minus_original"]
    assert secondary["confidence"] == 0.9875
    assert len(result["comparisons"]) == 2

    # Perturb every task and seed, retaining the original assignment of long contexts.
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 0.03, size=(48, 2))
    result = choose(new_fixed=nf + noise)
    stat = result["comparisons"]["new_fixed_minus_original"]
    source = comparison(tasks, nf + noise, 4, np.random.default_rng(36709))
    assert_close(stat["interval"], source["interval"])
    assert "task_intervals" not in stat
    for name in TASKS:
        assert_close(stat["task_intervals_unadjusted95"][name], source["task_intervals"][name])
    assert_close(stat["long"], summarize(tasks[long], (nf + noise)[long]).mean())
    assert_close(stat["shorter"], summarize(tasks[~long], (nf + noise)[~long]).mean())


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def refused(folder, checksum, detail):
    try:
        fresh.analyze(folder, checksum, detail)
    except ValueError:
        return
    raise AssertionError("corrupt evidence was accepted")


def check_read(folder, policies):
    # Reuse the published numbers as fixture values under new labels. All contrasts
    # against the same familiar policy must be exactly zero on every dataset.
    columns = ["number", "task", "context", "queries", "minority"]
    rows = read(old.ROOT / "context-errors.csv", old.ERRORS_SHA)
    detail = read(old.ROOT / "context-diagnostics.csv", old.DIAG_SHA)
    labels = [p + "_" + s for p in policies for s in LETTERS]
    copy = [
        {**{k: row[k] for k in columns}, **{"new_" + p: row[p] for p in labels}} for row in rows
    ]
    info = [dict(r, predictor="new_" + r["predictor"]) for r in detail if r["predictor"] in labels]
    evidence = folder / "scale-errors.csv"
    checks = folder / "scale-diagnostics.csv"
    seal = write(evidence, copy)
    diagnostics = write(checks, info)
    result = fresh.analyze(folder, seal, diagnostics)
    assert result["preference"] == "original"
    for name in policies:
        assert result["models"]["new_" + name] == result["models"][name]
        assert_close(result["comparisons"]["new_" + name + "_minus_" + name]["gain"], 0)
    if len(policies) > 1:
        assert_close(result["interaction"]["gain"], 0)
    assert len(read(DOC / "outcomes/errors.csv", FIRST)) == len(rows) == 48
    refused(folder, seal, "0" * 64)
    refused(folder, seal, write(checks, info[:-1]))
    refused(folder, seal, write(checks, info + info[:1]))
    diagnostics = write(checks, info)
    for change in (
        lambda r: r.pop(),
        lambda r: r.reverse(),
        lambda r: r[1].update(context="520"),
        lambda r: r[1].update(new_fixed_a="nan"),
        lambda r: r[1].update(queries="275"),
        lambda r: r[1].update(minority="1"),
        lambda r: [v.pop("new_fixed_b") for v in r],
        lambda r: [v.update(new_foo_a=v["new_fixed_b"]) for v in r],
    ):
        items = [dict(r) for r in copy]
        change(items)
        refused(folder, write(evidence, items), diagnostics)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions")
    check_rule()
    with TemporaryDirectory() as tmp:
        check_read(Path(tmp), ["fixed"])
        check_read(Path(tmp), ["fixed", "varied"])
    print(
        "verified invented effects, original paired errors, incomplete pairs and corrupted inputs"
    )
