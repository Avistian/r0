"""Source RandomFunction catalogs with stable identities for duplicated slots."""

from __future__ import annotations

from dataclasses import dataclass, replace

from r0.modules.priors.lib.categorical_preferences import CategoricalParameter
from r0.modules.priors.lib.joint_matrix_plans import JointMatrixPrior
from r0.modules.priors.lib.kumo_cluster_profile import KumoClusterSpec, cluster_spec

_DEFAULT = ("mlp", "tree", "disc", "lin", "quad", "gp", "em", "prod")
_PRESETS = {"default": _DEFAULT, "tabpfnv2": ("mlp", "tree", "disc")}
_FORCED = {"r0-linear-projection-v1": "lin", "r0-neural-reducer-v1": "mlp"}
_KUMO_NONPRODUCT = ("mlp", "tree", "disc", "lin", "quad", "gp", "em")
_CHEAP = ("gp", "tree", "disc", "lin", "quad")


def _expand(functions: str) -> tuple[str, ...]:
    if type(functions) is not str or not functions or len(functions) > 4096:
        raise ValueError("function catalog must be a nonempty bounded source token string")
    if functions in _FORCED:
        return (_FORCED[functions],)
    tokens = functions.split(",")
    mixed = "kumo-prod" in tokens and any(token in ("prod", "default") for token in tokens)
    families: list[str] = []
    for token in functions.split(","):
        if token == "kumo-prod":
            families.append("kumo-prod" if mixed else "prod")
        elif token in _PRESETS:
            families.extend(_PRESETS[token])
        elif token in _DEFAULT or cluster_spec(token) is not None:
            families.append(token)
        else:
            raise ValueError("unsupported source function token; whitespace is not stripped")
        if len(families) > 256:
            raise ValueError("function catalog exceeds the declared 256-slot categorical limit")
    return tuple(families)


@dataclass(frozen=True, slots=True)
class JointFunctionPrior:
    functions: str = "default"
    matrix: JointMatrixPrior = JointMatrixPrior()
    frequencies: int = 256
    max_discretization_cardinality: int = 256
    discretization_centers: int | None = None
    version: str = "joint-function-prior-v1"

    def __post_init__(self) -> None:
        _expand(self.functions)
        if self.version != "joint-function-prior-v1" or type(self.matrix) is not JointMatrixPrior:
            raise ValueError("function prior requires its version and a frozen matrix prior")
        if (
            type(self.frequencies) is not int
            or not 1 <= self.frequencies < 2**63
            or type(self.max_discretization_cardinality) is not int
            or not 1 <= self.max_discretization_cardinality < 2**63
            or (
                self.discretization_centers is not None
                and (
                    type(self.discretization_centers) is not int
                    or not 1 <= self.discretization_centers < 2**63
                )
            )
        ):
            raise ValueError("function counts must obey their explicit positive integer bounds")

    @property
    def kumo_product(self) -> bool:
        return "kumo-prod" in self.functions.split(",")

    @property
    def product_children(self) -> tuple[str, ...]:
        if not self.kumo_product:
            return _CHEAP
        clusters = tuple(t for t in self.functions.split(",") if cluster_spec(t) is not None)
        return tuple(
            v
            for family in _KUMO_NONPRODUCT
            for v in (clusters if family == "em" and clusters else (family,))
        )

    def is_kumo_slot(self, slot: str, *, cheap: bool = False) -> bool:
        request = self.request(cheap=cheap)
        if slot not in request.choices:
            raise ValueError("function slot is absent from its declared selector")
        if cheap:
            return False
        token = _expand(self.functions)[request.choices.index(slot)]
        return token == "kumo-prod" or (
            token == "prod" and self.kumo_product and not self.mixed_products
        )

    @property
    def mixed_products(self) -> bool:
        tokens = self.functions.split(",")
        return "kumo-prod" in tokens and any(t in ("prod", "default") for t in tokens)

    def child_prior(self, slot: str) -> JointFunctionPrior:
        if not self.mixed_products:
            return self
        clusters = tuple(t for t in self.functions.split(",") if cluster_spec(t) is not None)
        return replace(
            self,
            functions=",".join(("kumo-prod", *clusters)) if self.is_kumo_slot(slot) else "prod",
        )

    def request(self, *, cheap: bool = False) -> CategoricalParameter:
        if type(cheap) is not bool:
            raise ValueError("function selector scope must be Boolean")
        families = self.product_children if cheap else _expand(self.functions)
        return CategoricalParameter(
            "kumo_product_function_fct_type_v1"
            if cheap and self.kumo_product
            else "cheap_random_function_fct_type"
            if cheap
            else self.functions
            if self.functions in _FORCED
            else "kumo_random_function_fct_type_v1"
            if self.kumo_product
            else "random_function_fct_type",
            tuple(f"function-slot-{i}-{family}-v1" for i, family in enumerate(families)),
        )

    def family(self, slot: str, *, cheap: bool = False) -> str:
        request = self.request(cheap=cheap)
        if type(slot) is not str or slot not in request.choices:
            raise ValueError("function slot is absent from its declared selector")
        families = self.product_children if cheap else _expand(self.functions)
        family = families[request.choices.index(slot)]
        return (
            "em"
            if cluster_spec(family) is not None
            else "prod"
            if family == "kumo-prod"
            else family
        )

    def cluster_profile(self, slot: str, *, cheap: bool = False) -> KumoClusterSpec | None:
        request = self.request(cheap=cheap)
        if slot not in request.choices:
            raise ValueError("cluster slot differs from declared catalog")
        families = self.product_children if cheap else _expand(self.functions)
        return cluster_spec(families[request.choices.index(slot)])
