"""P1 cyclic feature-index shifts, with an explicit optional fixed offset."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class FeatureRotationPlan:
    shift: int | None = None
    version: str = "cyclic-feature-rotation-r0-v1"

    def __post_init__(self) -> None:
        if self.version != "cyclic-feature-rotation-r0-v1" or (
            self.shift is not None and (type(self.shift) is not int or not 0 <= self.shift <= 255)
        ):
            raise ValueError("feature rotation requires a bounded nonnegative cyclic shift")
