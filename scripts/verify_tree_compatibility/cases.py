"""Finite authored fitting cases; numeric category codes are explicit, not native splits."""

from itertools import product

from r0.modules import priors as p

BACKENDS = ("dt", "extra_trees", "rf", "gbdt", "xgboost")
TASKS = ("regression", "binary", "multiclass")
SCHEMAS = ("continuous", "mixed-coded")
RESAMPLING = ("full", "shared-bootstrap", "independent-bootstrap")


def cases():
    return product(BACKENDS, TASKS, SCHEMAS, RESAMPLING)


def build(backend: str, task: str, schema: str, mode: str):
    classes = 3 if task == "multiclass" else 2
    width = 2 if task == "regression" else classes if backend == "xgboost" and classes == 3 else 1
    source = p.FunctionalCausalRecipe(
        p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2),
        (
            p.FunctionalCausalNode(
                (), p.FrozenLinearFunction(((1.0, 0.0), (0.0, 1.0))), p.JointRootBase("gaussian", 2)
            ),
            *(
                p.FunctionalCausalNode(
                    (0,), p.FrozenLinearFunction(tuple((1.0, 0.0) for _ in range(width)))
                )
                for _ in range(2)
            ),
        ),
        ((0, 0), (0, 1)),
        ((2, 0),),
    )
    if backend == "xgboost":
        plan = p.PopulationXGBoostPlan(
            rows=48,
            input_width=2,
            output_width=width,
            depth=2,
            estimators=3,
            objective={
                "regression": "reg:squarederror",
                "binary": "binary:logistic",
                "multiclass": "multi:softprob",
            }[task],
        )
        target_width = plan.target_width
    else:
        plan = p.PopulationTreePlan(
            rows=48,
            input_width=2,
            output_width=width,
            depth=2,
            estimators=3,
            family=backend,
            task="regression" if task == "regression" else "classification",
            classes=classes,
            splitter="best",
        )
        target_width = width
    pool_plan = p.PopulationTreePlan(
        rows=48,
        input_width=2,
        output_width=target_width,
        task="regression" if task == "regression" else "classification",
        classes=classes,
    )
    inputs = tuple(
        (float(i - 24) / 8, float(i % 3) if schema == "mixed-coded" else float(i % 7) / 3)
        for i in range(48)
    )
    targets = tuple(
        tuple(
            x[0] ** 2 + j + 0.25 * x[1] if task == "regression" else float(i % classes)
            for j in range(target_width)
        )
        for i, x in enumerate(inputs)
    )
    pool = p.SharedFitPopulation(
        pool_plan,
        inputs,
        targets,
        (0, 3 if schema == "mixed-coded" else 0),
        p.shared_fit_parent_identity(source, 1),
        "authored-r0-tree-compatibility-v1",
    )
    return source, pool, ((1, plan), (2, plan)), p.SharedFitResampling(mode, 48, 67)
