"""Explicit vector laws for independent categorical centers and descendant embeddings."""

from dataclasses import dataclass

from r0.modules.priors.lib.activation_sampling import finite_number
from r0.modules.priors.lib.categorical_preferences import CategoricalParameter


@dataclass(frozen=True, slots=True)
class PrototypeConverterPrior:
    width: int = 4
    center_law: str = "normal"
    embedding_law: str = "normal"
    center_mean: float = 0.0
    center_scale: float = 1.0
    embedding_mean: float = 0.0
    embedding_scale: float = 1.0
    student_df: float = 3.0
    version: str = "independent-prototype-converter-prior-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "independent-prototype-converter-prior-r0-v1"
            or type(self.width) is not int
            or not 1 <= self.width <= 256
            or any(
                law not in ("normal", "uniform", "laplace", "student_t")
                for law in (self.center_law, self.embedding_law)
            )
            or any(
                not finite_number(v)
                for v in (
                    self.center_mean,
                    self.center_scale,
                    self.embedding_mean,
                    self.embedding_scale,
                    self.student_df,
                )
            )
            or self.center_scale < 0
            or self.embedding_scale < 0
            or self.student_df <= 0
        ):
            raise ValueError("prototype converter requires explicit finite vector laws and width")

    @property
    def modes(self) -> tuple[str, ...]:
        return ("prototype_embed",)

    def request(self) -> CategoricalParameter:
        return CategoricalParameter("cat_mode", self.modes)

    def converter_version(self, mode: str) -> str:
        if mode != "prototype_embed":
            raise ValueError("prototype prior supports only its independent embedding mode")
        return "independent-prototype-converter-r0-v1"
