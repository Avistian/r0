"""Small editable analytic starting points for the shared explorer."""

from dataclasses import asdict
from typing import Any

from r0.modules.priors import (
    Combination,
    CompositeRecipe,
    FourierRecipe,
    FrozenLinearFunction,
    FunctionalCausalNode,
    FunctionalCausalRecipe,
    FunctionComponent,
    GaussianProcessRecipe,
    GroupedLinearRecipe,
    JointRootBase,
    LinearRecipe,
    PolynomialRecipe,
    QuadraticRecipe,
    SmoothRecipe,
)


def recipe_examples() -> dict[str, Any]:
    """Editable starting points; not a production mixture or throughput claim."""
    recipes = {
        "Linear": LinearRecipe(),
        "Causal chain example (linear fork)": FunctionalCausalRecipe(
            LinearRecipe(
                rows=32, context_rows=16, features=2, signal_features=2, active_features=2
            ),
            (
                FunctionalCausalNode(
                    (), FrozenLinearFunction(((1.25,),)), JointRootBase("gaussian", 1)
                ),
                FunctionalCausalNode(
                    (), FrozenLinearFunction(((1.75,),)), JointRootBase("gaussian", 1)
                ),
                FunctionalCausalNode((0, 1), FrozenLinearFunction(((2.25, 1.5),))),
            ),
            ((0, 0), (1, 0)),
            ((2, 0),),
        ),
        "Grouped linear": GroupedLinearRecipe(),
        "Polynomial": PolynomialRecipe(),
        "Quadratic": QuadraticRecipe(),
        "Random Fourier features": FourierRecipe(),
        "Periodic": FourierRecipe(family="periodic", terms=16),
        "Smooth radial": SmoothRecipe(),
        "Smooth sinusoidal": SmoothRecipe(family="sinusoidal"),
        "Exact Gaussian process": GaussianProcessRecipe(),
        "Composition": CompositeRecipe(
            components=(FunctionComponent(LinearRecipe()), FunctionComponent(PolynomialRecipe())),
            expression=Combination("product", (0, 1)),
        ),
    }
    return {name: asdict(recipe) for name, recipe in recipes.items()}
