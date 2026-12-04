"""Independent conditional arithmetic for authored native and converted categorical graphs."""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def controls(features: int = 3, *, categorical: bool = False) -> p.LinearRecipe:
    return p.LinearRecipe(
        rows=16,
        context_rows=8,
        features=features,
        signal_features=features,
        active_features=features,
        task_type="multiclass" if categorical else "regression",
        classes=3 if categorical else 0,
    )


def scalar_recipe() -> p.NativeCausalRecipe:
    binary = p.VariableDomain("binary", ("no", "yes"), "threshold", (0.0,))
    category = p.VariableDomain("categorical", ("red", "green", "blue"), "softmax")
    return p.NativeCausalRecipe(
        controls(categorical=True),
        (
            p.NativeCausalNode(
                p.FunctionalCausalNode(
                    (), p.FrozenLinearFunction(((1.0,),)), p.JointRootBase("gaussian", 1)
                )
            ),
            p.NativeCausalNode(
                p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((1.0,),))), binary
            ),
            p.NativeCausalNode(
                p.FunctionalCausalNode((1,), p.FrozenLinearFunction(((10.0, 20.0),)))
            ),
            p.NativeCausalNode(
                p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((-1.0,), (0.0,), (1.0,)))),
                category,
            ),
            p.NativeCausalNode(
                p.FunctionalCausalNode(
                    (3,),
                    p.FrozenLinearFunction(((1.0, 0.0, -1.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 1.0))),
                ),
                category,
            ),
        ),
        ((1, 0), (2, 0), (3, 0)),
        (4, 0),
    )


def vector_recipe() -> p.NativeVectorRecipe:
    domains = (
        p.VariableDomain(),
        p.VariableDomain("binary", ("no", "yes"), "threshold", (0.0,)),
        p.VariableDomain("categorical", ("a", "b", "c"), "softmax"),
    )
    return p.NativeVectorRecipe(
        controls(4),
        (
            p.NativeVectorNode(
                p.FunctionalCausalNode(
                    (),
                    p.FrozenLinearFunction(((1.0,), (1.0,), (-1.0,), (0.0,), (1.0,))),
                    p.JointRootBase("gaussian", 1),
                ),
                domains,
            ),
            p.NativeVectorNode(
                p.FunctionalCausalNode(
                    (0,), p.FrozenLinearFunction(((1.0, 0.0, 10.0, 0.0, 1.0, 2.0),) * 2)
                ),
                domains[:2],
            ),
        ),
        ((0, 0), (0, 1), (0, 2), (1, 1)),
        (1, 0),
    )


def converted_recipe(mode: str) -> p.ConvertedCausalRecipe:
    soft = mode.startswith("softmax")
    converter = p.CategoricalConverter(
        "kind",
        0,
        2,
        ("left", "right"),
        mode,
        ((-2.0, -3.0), (4.0, 5.0)),
        mean=(0.2, -0.4) if soft else (),
        scale=(0.5, 2.0) if soft else (),
        bias=(0.3, -0.1) if soft else (),
        factor=1.3 if soft else 1.0,
        post_function=p.FrozenLinearFunction(((2.0, 0.0), (0.0, 3.0)))
        if mode == "neighbor_func"
        else None,
    )
    return p.ConvertedCausalRecipe(
        controls(1),
        (
            p.ConvertedCausalNode(
                p.FunctionalCausalNode(
                    (),
                    p.FrozenLinearFunction(((1.0,), (-1.0,))),
                    p.JointRootBase("gaussian", 1),
                    noise_scale=(0.2, 0.2),
                    pipeline=p.CausalNodePipeline(2, node_importance=2.0),
                ),
                (converter,),
            ),
            p.ConvertedCausalNode(
                p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((2.0, 1.0),)))
            ),
        ),
        (p.ConvertedReadout(0, capture="kind"),),
        p.ConvertedReadout(1, channel=0),
    )


def softmax(values: np.ndarray) -> np.ndarray:
    weights = np.exp(values - values.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def emit(probability: np.ndarray, uniforms: np.ndarray) -> np.ndarray:
    cdf = probability.cumsum(axis=1)
    cdf[:, -1] = 1.0
    return (uniforms.reshape(-1, 1) >= cdf).sum(axis=1)


def trace(task: p.TrainingTask) -> dict[str, np.ndarray]:
    return {
        n["id"]: np.asarray(n["values"])
        for n in p.explain_generation(task, list(range(16)))["nodes"]
        if "values" in n
    }


def check(actual: Any, expected: Any) -> float:
    a, b = np.asarray(actual), np.asarray(expected)
    np.testing.assert_allclose(a, b, rtol=2e-14, atol=2e-14)
    return float(np.max(np.abs(a - b)))


def same(left: p.TrainingTask, right: p.TrainingTask) -> None:
    assert left.recipe_json == right.recipe_json
    assert left.mechanism_json == right.mechanism_json
    assert left.episode() == right.episode()
    for key in ("inputs", "targets", "scores", "probabilities", "context_indices", "query_indices"):
        a, b = getattr(left, key), getattr(right, key)
        assert (a is None and b is None) or (a is not None and b is not None and torch.equal(a, b))


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    if out.exists():
        raise ValueError("preserve prior evidence: output must be fresh")
    out.mkdir()
    records: list[dict[str, Any]] = []
    for name, recipe in (("native-scalar", scalar_recipe()), ("native-vector", vector_recipe())):
        task = p.generate_task(recipe, seed=23, task_id=0)
        nodes = trace(task)
        if name == "native-scalar":
            x = nodes["causal-0"][:, 0]
            check(task.inputs[:, 0], x >= 0)
            check(task.inputs[:, 1], 10 + 10 * (x >= 0))
            parent_p = softmax(np.stack((-x, np.zeros_like(x), x), axis=1))
            parent = emit(parent_p, nodes["uniform-3"])
            check(task.inputs[:, 2], parent)
            logits = np.array([[1.0, 0.0, -1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 1.0]])[parent]
            probability = softmax(logits)
            error = check(task.probabilities, probability)
            check(task.targets, emit(probability, nodes["uniform-4"]))
            assert task.classes == ("red", "green", "blue")
            wrong_delta = float(np.max(np.abs(task.inputs[:, 1].numpy() - 10 * (x >= 0))))
        else:
            x, binary, category = task.inputs[:, :3].numpy().T
            check(binary, x >= 0)
            expected = x + 10 * binary + category
            error = check(task.targets, expected)
            check(task.inputs[:, 3], expected >= 0)
            variant = replace(
                recipe,
                task=controls(2, categorical=True),
                nodes=(recipe.nodes[0],),
                observed=((0, 0), (0, 1)),
                target=(0, 2),
            )
            cat_task = p.generate_task(variant, seed=23, task_id=0)
            probability = softmax(np.stack((-x, np.zeros_like(x), x), axis=1))
            check(cat_task.probabilities, probability)
            check(cat_task.targets, emit(probability, trace(cat_task)["uniform-0-2"]))
            check(category, cat_task.targets)
            pair = p.generate_causal_pair(
                recipe,
                interventions=(p.NativeVectorHardIntervention(0, 2, category="c"),),
                seed=23,
                task_id=0,
            )
            check(pair.after.inputs[:, :2], task.inputs[:, :2])
            check(pair.after.targets, x + 10 * binary + 2)
            check(pair.after.targets - pair.before.targets, 2 - category)
            g.save_causal_pair(out / "vector-pair", pair, max_bytes=5_000_000)
            same(g.load_causal_pair(out / "vector-pair").after, pair.after)
            wrong_delta = float(
                np.max(np.abs(pair.after.targets.numpy() - pair.before.targets.numpy()))
            )
        archive = out / f"{name}.zip"
        g.save_group(archive, [(0, task)], max_bytes=5_000_000)
        same(next(g.load_group(archive)), task)
        with g.OnlineDatasetStream(
            g.RunRequest(recipe, seed=23, count=1, max_seconds=30, max_bytes=5_000_000), workers=1
        ) as stream:
            item = next(stream)
            same(item.task, task)
            stream.acknowledge(item.task_id, used_for_training=False)
            assert stream.state_dict()["trained"] == 0
        assert wrong_delta > 0
        records.append(
            {
                "case": name,
                "max_error": error,
                "wrong_encoding_or_display_only_delta": wrong_delta,
                "classes": task.classes,
                "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                "probabilities": probability.tolist(),
                "inputs": task.inputs.numpy().tolist(),
                "targets": task.targets.numpy().tolist(),
                "archive_online_equal": True,
                "trained": 0,
            }
        )
    for mode in (
        "neighbor_id",
        "neighbor_disc",
        "neighbor_func",
        "neighbor_int",
        "softmax_id",
        "softmax_disc",
        "softmax_int",
    ):
        recipe = converted_recipe(mode)
        task = p.generate_task(recipe, seed=23, task_id=0)
        nodes = trace(task)
        root = nodes["root-0"][:, 0]
        values = np.stack((root, -root), axis=1)
        check(nodes["function-0"], values)
        representatives = np.array([[-2.0, -3.0], [4.0, 5.0]])
        if mode.startswith("softmax"):
            probability = softmax(1.3 * (values - [0.2, -0.4]) / [0.5, 2.0] + [0.3, -0.1])
            category = emit(probability, nodes["pipeline-0-category-kind-uniforms"])
        else:
            category = (
                ((values[:, None, :] - representatives[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
            )
            probability = np.eye(2)[category]
        state = values if mode.endswith("_id") else representatives[category]
        if mode.endswith("_int"):
            state = np.repeat(category[:, None], 2, axis=1)
        if mode == "neighbor_func":
            state = state * [2.0, 3.0]
        expected = 2 * (state + 0.2 * nodes["exogenous-0"]) @ [2.0, 1.0]
        error = check(task.targets, expected)
        check(task.inputs[:, 0], category)
        check(nodes["pipeline-0-category-kind-probabilities"], probability)
        pair = p.generate_causal_pair(
            recipe,
            interventions=(p.ConverterHardIntervention(0, "kind", "right"),),
            seed=23,
            task_id=0,
        )
        check(pair.after.targets, expected)
        check(pair.after.inputs, np.ones((16, 1)))
        hard = p.generate_causal_pair(
            recipe, interventions=(p.HardIntervention(0, (0, 1), (3.0, 4.0)),), seed=23, task_id=0
        )
        check(hard.after.targets, np.full(16, 10.0))
        check(hard.after.inputs, task.inputs)
        state_error = None
        if not mode.endswith("_id"):
            changed = p.generate_causal_pair(
                recipe,
                interventions=(
                    p.ConverterHardIntervention(0, "kind", "right", "representation_and_capture"),
                ),
                seed=23,
                task_id=0,
            )
            rep = np.array([1.0, 1.0]) if mode.endswith("_int") else np.array([4.0, 5.0])
            if mode == "neighbor_func":
                rep *= [2.0, 3.0]
            state_error = check(
                changed.after.targets, 2 * (rep + 0.2 * nodes["exogenous-0"]) @ [2.0, 1.0]
            )
        destination = out / mode
        g.save_causal_pair(destination, pair, max_bytes=5_000_000)
        same(g.load_causal_pair(destination).after, pair.after)
        refused = False
        try:
            p.compare_causal_pair(pair.before, replace(pair.after, source_task_id="0" * 64))
        except ValueError:
            refused = True
        assert refused
        if mode == "neighbor_disc":
            with g.OnlineDatasetStream(
                g.RunRequest(recipe, seed=23, count=1, max_seconds=30, max_bytes=5_000_000),
                workers=1,
            ) as stream:
                item = next(stream)
                same(item.task, task)
                stream.acknowledge(item.task_id, used_for_training=False)
                assert stream.state_dict()["trained"] == 0
        wrong_delta = float(
            np.max(np.abs(expected - (state + 0.2 * nodes["exogenous-0"]) @ [2.0, 1.0]))
        )
        assert wrong_delta > 0
        records.append(
            {
                "case": mode,
                "max_error": error,
                "representation_cut_error": state_error,
                "missing_importance_counterfactual_delta": wrong_delta,
                "wrong_identity_refused": refused,
                "function_values": values.tolist(),
                "exogenous": nodes["exogenous-0"].tolist(),
                "probabilities": probability.tolist(),
                "uniforms": nodes["pipeline-0-category-kind-uniforms"].tolist()
                if mode.startswith("softmax")
                else None,
                "category": category.tolist(),
                "targets": expected.tolist(),
                "capture_only_preserves_descendants": True,
                "final_state_preserves_capture": True,
            }
        )
    base = scalar_recipe()
    nodes = list(base.nodes)
    nodes[0] = replace(
        nodes[0], equation=replace(nodes[0].equation, function=p.FrozenLinearFunction(((0.0,),)))
    )
    for i in (3, 4):
        nodes[i] = replace(nodes[i], domain=replace(nodes[i].domain, emission="argmax"))
    tied = p.generate_task(replace(base, nodes=tuple(nodes)), seed=23, task_id=0)
    check(tied.inputs[:, 0], np.ones(16))
    check(tied.inputs[:, 2], np.zeros(16))
    assert tied.classes == ("red", "green", "blue")
    refusals: list[dict[str, str]] = []
    for label, operation in (
        ("duplicate_vocabulary", lambda: p.VariableDomain("categorical", ("x", "x"), "argmax")),
        (
            "converter_nonfinite_input",
            lambda: (
                converted_recipe("neighbor_disc")
                .nodes[0]
                .converters[0]
                .apply(torch.tensor([[float("nan"), 0.0]]))
            ),
        ),
        (
            "converter_uniform_one",
            lambda: (
                converted_recipe("softmax_disc")
                .nodes[0]
                .converters[0]
                .apply(torch.zeros((1, 2)), uniforms=torch.ones(1))
            ),
        ),
        (
            "vector_unknown_category",
            lambda: p.CausalInterventionRecipe(
                vector_recipe(), (p.NativeVectorHardIntervention(0, 2, category="missing"),)
            ),
        ),
    ):
        try:
            operation()
        except ValueError as exc:
            refusals.append({"case": label, "error": str(exc)})
        else:
            raise AssertionError(f"missing refusal: {label}")
    write(
        out / "receipt" / "boundaries.json",
        {
            "threshold_zero": 1,
            "argmax_tie": 0,
            "declared_vocabulary": tied.classes,
            "refusals": refusals,
        },
    )
    for record in records:
        write(out / "receipt" / f"{record['case']}.json", record)
    write(
        out / "receipt" / "summary.json",
        {
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "runtime_source_sha256": {
                name: hashlib.sha256(
                    (Path(p.__file__).parent / "lib" / name).read_bytes()
                ).hexdigest()
                for name in (
                    "native_evaluation.py",
                    "native_vector_evaluation.py",
                    "categorical_converter.py",
                    "converted_evaluation.py",
                    "converter_intervention_execution.py",
                )
            },
            "numpy": np.__version__,
            "torch": torch.__version__,
            "cases": len(records),
            "online_families": 3,
            "foundation_training": 0,
            "oracle": (
                "Independent NumPy arithmetic conditional on retained primitive draws; "
                "not an RNG law proof"
            ),
            "source_equivalence": "NOT_VERIFIED",
            "status": "PASS",
        },
    )
    print(json.dumps({"status": "PASS", "cases": len(records)}))


if __name__ == "__main__":
    main()
