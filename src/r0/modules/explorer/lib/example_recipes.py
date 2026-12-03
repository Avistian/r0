"""Small editable analytic starting points for the shared explorer."""

from dataclasses import asdict
from typing import Any

from r0.modules.priors import (
    Combination,
    CompositeRecipe,
    FourierRecipe,
    FunctionComponent,
    GaussianProcessRecipe,
    GroupedLinearRecipe,
    LinearRecipe,
    PolynomialRecipe,
    QuadraticRecipe,
    SmoothRecipe,
)


def recipe_examples() -> dict[str, Any]:
    """Editable starting points; not a production mixture or throughput claim."""
    recipes = {
        "Linear": LinearRecipe(),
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
