"""Finite generator and authored regime matrix; retain every attempted disposition."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from tree_cases import recipes as tree_recipes

from r0.modules import priors as p
from r0.modules.episodes import Feature, PredictorView, Row
from r0.modules.explorer import ExplorerSession
from r0.modules.generation import save_group
from r0.modules.model import LearnerConfig, TinyLearner, load_predictor_view, save_inspection
from r0.modules.replay import oracle_replay, parse_oracle_config

ROOT = Path(__file__).resolve().parents[2]


def write(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    model = TinyLearner(
        replace(LearnerConfig(), max_context=128, max_queries=32, max_features=32),
        rng=torch.Generator().manual_seed(31),
    ).eval()
    records = []

    def inspect(name, factory, origin):
        path = out / name
        path.mkdir()
        try:
            task = factory()
            if isinstance(task, PredictorView):
                view = task
            else:
                save_group(path / "privileged-task.zip", [(0, task)], max_bytes=8 * 1024**2)
                view = task.episode().predictor_view()
                write(path / "recipe.json", json.loads(task.recipe_json))
            result = save_inspection(model, view, path / "forward")
            alone = replace(view, queries=view.queries[:1])
            with torch.no_grad():
                single = model.forward(alone).values
            torch.testing.assert_close(result.prediction.values[:1], single, rtol=1e-5, atol=1e-6)
            record = dict(
                case=name,
                source=origin,
                status="VERIFIED",
                scope="saved forward compatibility and first-query chunking",
                shape=[len(view.context), len(view.queries), len(view.features)],
                task_type=view.task_type,
            )
        except Exception as error:
            record = dict(
                case=name, source=origin, status="REJECT", error=f"{type(error).__name__}: {error}"
            )
        records.append(record)
        write(path / "result.json", record)

    examples = ExplorerSession(out / "explorer").request("examples", {})["examples"]
    for i, (name, document) in enumerate(examples.items()):
        controls = document.get("task", document)
        controls.update(rows=16, context_rows=8)
        recipe = p.recipe_from_dict(document)
        inspect(
            f"generator-{i:02d}",
            lambda recipe=recipe: p.generate_task(recipe, seed=31, task_id=0),
            name,
        )
    controls = p.LinearRecipe(
        rows=16, context_rows=8, features=2, signal_features=2, active_features=2
    )
    for family in ("hard", "soft"):
        for leaf in ("constant", "linear", "tanh", "sin"):
            request = p.TreeExtensionRequest(
                controls, families=(family,), leaf_families=(leaf,), min_depth=2, max_depth=2
            )
            recipe = p.sample_tree_extension(request, rng=np.random.default_rng(31)).recipe
            inspect(
                f"tree-{family}-{leaf}",
                lambda recipe=recipe: p.generate_task(recipe, seed=31, task_id=0),
                "r0 tree extension; frozen recipe in artifact",
            )
    for name, recipe in tree_recipes():
        inspect(
            "tree-" + name,
            lambda recipe=recipe: p.generate_task(recipe, seed=31, task_id=0),
            "authored frozen structure; fitted snapshot does not claim a fresh fit",
        )
    base = PredictorView(
        "regression",
        (Feature("x", "continuous"),),
        (Row("c0", (0.0,)), Row("c1", (2.0,))),
        (0.0, 1.0),
        (Row("q0", (1.0,)), Row("q1", (3.0,))),
        (),
        None,
    )
    cases = {
        "constant-target": replace(base, context_targets=(7.0, 7.0)),
        "weak-target": replace(base, context_targets=(0.0, 1e-12)),
        "heavy-tail": replace(base, context=(Row("c0", (-1e100,)), Row("c1", (1e100,)))),
        "extreme-target": replace(
            base, context_targets=(-1.7976931348623157e308, 1.7976931348623157e308)
        ),
        "all-missing": replace(base, context=(Row("c0", (None,)), Row("c1", (None,)))),
        "missing-vs-zero": replace(base, context=(Row("c0", (None,)), Row("c1", (0.0,)))),
        "imbalanced-absent-class": replace(
            base,
            task_type="multiclass",
            context_targets=("a", "a"),
            classes=("a", "b", "c"),
            class_provenance="authored",
        ),
        "max-classes": replace(
            base,
            task_type="multiclass",
            context_targets=("k0", "k31"),
            classes=tuple(f"k{i}" for i in range(32)),
            class_provenance="authored",
        ),
        "one-context": replace(
            base, context=base.context[:1], context_targets=base.context_targets[:1]
        ),
        "count-binary": replace(
            base,
            features=(Feature("count", "count"), Feature("bit", "binary")),
            context=(Row("c0", (0, 0)), Row("c1", (100, 1))),
            queries=(Row("q0", (10, 0)), Row("q1", (None, None))),
        ),
    }
    cases["rare-unknown-categories"] = replace(
        base,
        features=(Feature("cat", "categorical"),),
        context=tuple(Row(f"c{i}", (f"category-{i:02d}",)) for i in range(35)),
        context_targets=tuple(float(i % 2) for i in range(35)),
        queries=(Row("q0", ("category-34",)), Row("q1", ("unseen",))),
    )
    cases["mixed-ordinal-timestamp"] = replace(
        base,
        features=(
            Feature("x", "continuous"),
            Feature("cat", "categorical"),
            Feature("rank", "ordinal", ("low", "medium", "high")),
            Feature("time", "timestamp", unit="ns", timezone="UTC"),
        ),
        context=(Row("c0", (0.0, "a", "low", 10**18)), Row("c1", (None, "b", "high", 10**18 + 2))),
        queries=(
            Row("q0", (0.0, "unseen", "medium", 10**18 + 1)),
            Row("q1", (None, None, None, None)),
        ),
    )
    cases["structured-missing"] = replace(
        base,
        features=(Feature("x", "continuous"), Feature("related", "continuous")),
        context=tuple(Row(f"c{i}", (float(i), None if i > 2 else float(i))) for i in range(8)),
        context_targets=tuple(float(i) for i in range(8)),
        queries=(Row("q0", (1.0, 1.0)), Row("q1", (7.0, None))),
    )
    cases["coarsened-observations"] = replace(
        base,
        context=(Row("c0", (0.0,)), Row("c1", (0.0,))),
        queries=(Row("q0", (0.0,)), Row("q1", (1.0,))),
    )
    noisy = replace(controls, noise_ratio=0.5)
    inspect(
        "noisy-linear",
        lambda: p.generate_task(noisy, seed=31, task_id=0),
        "existing linear generator; noise standard deviation / signal std = 0.5",
    )
    for name, view in cases.items():
        inspect(name, lambda view=view: view, "authored learner regime; not a sampled generator")
    # Broad allowed shape: correlated, redundant, constant/nuisance columns.
    view = replace(
        base,
        features=tuple(Feature(f"f{i}", "continuous") for i in range(32)),
        context=tuple(
            Row(f"c{i}", tuple(float(i % (j + 1)) for j in range(32))) for i in range(128)
        ),
        context_targets=tuple(float(i % 3) for i in range(128)),
        queries=tuple(
            Row(f"q{i}", tuple(float(i % (j + 1)) for j in range(32))) for i in range(32)
        ),
    )
    inspect("wide-long-correlated", lambda: view, "authored maximum-capacity shape")
    for name in ("coin-four", "multiclass", "gp-linear"):
        report = oracle_replay(
            parse_oracle_config((ROOT / "configs/oracles" / f"{name}.toml").read_text())
        )
        input_path = out / f"{name}-input.json"
        write(input_path, report["predictor_view"])
        inspect(
            "oracle-" + name,
            lambda path=input_path: load_predictor_view(path),
            "#22 oracle input only",
        )
    write(
        out / "coverage.json",
        dict(
            initialization_seed=31,
            generation_seed=31,
            config=asdict(model.config),
            cases=records,
            status_scope="finite executed matrix, not exhaustive combinations",
            unmeasured=["training quality", "GPU", "hosted Colab"],
        ),
    )
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
