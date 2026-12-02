"""Explicit finite r0 corpus recipes, not named paper/checkpoint reproductions."""

from dataclasses import asdict

import numpy as np

from r0.modules import priors as p

FAMILIES = (
    "linear",
    "polynomial",
    "gp",
    "network",
    "direct",
    "oblivious",
    "fitted",
    "tabicl-mlp-reference",
)
TASKS = ("regression", "binary", "multiclass")


def recipe_for(entry):
    family, kind, seed = entry["family"], entry["task_type"], entry["seed"]
    features, depth = entry["features"], entry["depth"]
    classes = 0 if kind == "regression" else 2 if kind == "binary" else 3
    width = classes if kind == "multiclass" else 1
    higher = entry["regime"] == "higher-noise"
    task = p.LinearRecipe(
        rows=256,
        context_rows=192,
        features=features,
        signal_features=features,
        active_features=features,
        task_type=kind,
        classes=classes,
        noise_ratio=0.5 if kind == "regression" and higher else 0.0,
        separation=1.0 if kind == "regression" or higher else 3.0,
    )
    metadata = {"specification": entry, "source_equivalence": "NOT_VERIFIED"}
    if family == "tabicl-mlp-reference":
        return tabicl_reference(entry, task, classes), metadata
    if family == "linear":
        return task, metadata
    if family == "polynomial":
        return p.PolynomialRecipe(task=task, degree=3, calibration_rows=256), metadata
    if family == "gp":
        return p.GaussianProcessRecipe(task=task, calibration_rows=32), metadata
    if family == "network":
        network = p.sample_network(
            p.NetworkSamplingRequest(
                input_width=features,
                widths=(entry["hidden_width"], width),
                families=("dense",),
                activations=(p.CausalActivation("tanh"),),
                weight_laws=("xavier-normal",),
                fan_in=False,
                dropout=0.0,
            ),
            named_rng=np.random.default_rng([seed, 1]),
            raw_rng=np.random.default_rng([seed, 2]),
        )
        return p.NetworkRecipe(task, network), metadata
    if family == "direct":
        sampled = p.sample_recursive_forest(
            p.RecursiveForestPlan(
                input_width=features,
                intervals=((-2.0, 2.0),) * features,
                estimators=1,
                min_depth=depth,
                max_depth=depth,
                source="r0-extension-v1",
                leaf_mean=(0.0,) * width,
                leaf_scale=(1.0,) * width,
            ),
            rng=np.random.default_rng(seed),
        )
        function = p.FrozenRecursiveForestFunction(sampled)
    elif family == "oblivious":
        rng = np.random.default_rng(seed)
        selected = tuple(int(v) for v in rng.integers(features, size=depth))
        thresholds = tuple(float(v) for v in rng.uniform(-1, 1, size=depth))
        leaves = tuple(tuple(float(v) for v in row) for row in rng.normal(size=(2**depth, width)))
        function = p.FrozenTreeFunction(features, (selected,), (thresholds,), (leaves,))
    else:
        fitted = p.fit_fitted_tree(
            p.FittedTreePlan(
                input_width=features,
                output_width=width,
                rows=128,
                depth=depth,
                estimators=1,
                splitter="best",
            ),
            input_rng=np.random.default_rng([seed, 1]),
            target_rng=np.random.default_rng([seed, 2]),
            backend_rng=np.random.default_rng([seed, 3]),
        )
        function = fitted.function
        metadata["independent_fit_receipt"] = asdict(fitted)
    identity = tuple(tuple(float(i == j) for j in range(features)) for i in range(features))
    recipe = p.FunctionalCausalRecipe(
        task,
        (
            p.FunctionalCausalNode(
                (), p.FrozenLinearFunction(identity), p.JointRootBase("gaussian", features)
            ),
            p.FunctionalCausalNode((0,), function),
        ),
        tuple((0, i) for i in range(features)),
        tuple((1, i) for i in range(width)),
    )
    return recipe, metadata


def tabicl_reference(entry, task, classes):
    from dataclasses import replace

    seed = entry["seed"]
    streams = [np.random.default_rng([seed, 50 + i]) for i in range(10)]
    group = p.sample_tabicl_group_prior(0, rng=streams[0], is_causal=False)
    subgroup = p.sample_tabicl_subgroup(group, 0, rng=streams[1], mechanism_policy="mlp")
    carrier = replace(task, task_type="regression", classes=0, noise_ratio=0.0, separation=1.0)
    scalar = p.sample_tabicl_scalar_mlp(
        subgroup,
        carrier,
        seed=seed,
        task_id=entry["task_id"],
        named_rng=streams[2],
        weight_rng=streams[3],
        noise_rng=streams[4],
        root_model_rng=streams[5],
        root_selection_rng=streams[6],
        population_rng=streams[7],
        activation_rng=streams[8],
    )
    options = p.TabICLConversionOptions(
        3,
        classes,
        str(group.switch("multiclass_type")),
        cat_prob=0.0,
    )
    return p.convert_tabicl_scalar_mlp(scalar, options, rng=streams[9])
