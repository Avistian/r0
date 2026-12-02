"""Caller-declared LOW/MILD/HARD realism supports, with no inferred paper defaults."""

from dataclasses import dataclass
from typing import cast

from r0.modules.priors.lib.activation_sampling import finite_number

RANGE_FIELDS = (
    "missing_rate",
    "tail_scale",
    "confounding",
    "shortcut_fraction",
    "shortcut_strength",
    "shift",
)


@dataclass(frozen=True, slots=True)
class RealismProfile:
    name: str
    missing_rate: tuple[float, float]
    tail_scale: tuple[float, float]
    confounding: tuple[float, float]
    shortcut_fraction: tuple[float, float]
    shortcut_strength: tuple[float, float]
    shift: tuple[float, float]
    version: str = "r0-realism-profile-v1"

    def __post_init__(self) -> None:
        if self.name not in ("LOW", "MILD", "HARD") or self.version != "r0-realism-profile-v1":
            raise ValueError("realism profile requires LOW/MILD/HARD and an explicit version")
        for field in RANGE_FIELDS:
            value = cast(tuple[float, float], getattr(self, field))
            cap = 1 if field in ("missing_rate", "shortcut_fraction") else 1e6
            if (
                type(value) is not tuple
                or len(value) != 2
                or any(not finite_number(v) for v in value)
                or not 0 <= value[0] <= value[1] <= cap
            ):
                raise ValueError("realism ranges require bounded increasing finite endpoints")


@dataclass(frozen=True, slots=True)
class RealismProfiles:
    low: RealismProfile
    mild: RealismProfile
    hard: RealismProfile

    def __post_init__(self) -> None:
        profiles = (self.low, self.mild, self.hard)
        if any(type(p) is not RealismProfile for p in profiles) or tuple(
            p.name for p in profiles
        ) != ("LOW", "MILD", "HARD"):
            raise ValueError("realism bundle requires named LOW/MILD/HARD profiles")
        for field in RANGE_FIELDS:
            a, b, c = (getattr(p, field) for p in profiles)
            if not (c[0] <= b[0] <= a[0] <= a[1] <= b[1] <= c[1]):
                raise ValueError("LOW/MILD/HARD ranges must have progressively nested support")


@dataclass(frozen=True, slots=True)
class RealismLayout:
    columns: tuple[int, ...]
    shortcut_columns: tuple[int, ...]
    student_df: float
    query_multiplier: float
    shortcut_noise: float
    version: str = "r0-realism-layout-v1"

    def __post_init__(self) -> None:
        if self.version != "r0-realism-layout-v1":
            raise ValueError("unknown realism layout version")
        for columns in (self.columns, self.shortcut_columns):
            if (
                type(columns) is not tuple
                or len(columns) > 256
                or any(type(c) is not int or not 0 <= c < 256 for c in columns)
                or len(set(columns)) != len(columns)
            ):
                raise ValueError("realism layout requires bounded unique columns")
        if (
            not self.columns
            or set(self.columns) & set(self.shortcut_columns)
            or any(
                not finite_number(v)
                for v in (self.student_df, self.query_multiplier, self.shortcut_noise)
            )
            or self.student_df <= 0
            or not -1 <= self.query_multiplier <= 1
            or self.shortcut_noise < 0
        ):
            raise ValueError(
                "realism layout requires disjoint source/shortcut columns and finite controls"
            )
