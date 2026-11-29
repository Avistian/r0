"""Bounded observation-regime and shared scalar sampling, independent of task values."""

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from typing import Any, cast

import numpy as np

from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator
from r0.modules.priors.lib.network_scalar_priors import (
    NetworkScalarLaw,
    NetworkScalarPrior,
    NetworkScalarValue,
    realize_scalar,
    resolve_scalar_law,
)
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits, RawDrawRecord

_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}\Z")
_FIELDS = {
    "plan",
    "seed",
    "latent",
    "latent_provenance",
    "simulator_driver",
    "measurements",
    "encodings",
    "quantiles",
    "target_noise",
    "target_transform",
    "confounding",
    "query_shifts",
    "moments",
    "imputations",
}
_SAMPLED_FIELDS = _FIELDS - {"seed", "latent", "latent_provenance", "simulator_driver"}
_RAW_LIMITS = RawDrawLimits(draws=1024, numbers=8192, working_bytes=8 * 1024**2)


def _encode(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _name(value: str) -> bool:
    return type(value) is str and bool(_NAME.fullmatch(value))


def _child(container: Any, key: str | int) -> Any:
    if type(container) is dict and type(key) is str:
        mapping = cast(dict[str, Any], container)
        if key in mapping:
            return mapping[key]
    elif type(cast(Any, container)) is list and type(key) is int:
        sequence = cast(list[Any], container)
        if 0 <= key < len(sequence):
            return sequence[key]
    raise ValueError("observation parameter path does not exist")


def _location(document: dict[str, Any], path: tuple[str | int, ...]) -> tuple[Any, str | int]:
    current: Any = document
    for key in path[:-1]:
        current = _child(current, key)
    value = _child(current, path[-1])
    if (
        type(value) not in (int, float)
        or type(value) is int
        and abs(value) >= 2**53
        or type(value) is float
        and not math.isfinite(value)
    ):
        raise ValueError("observation parameter must address a bounded finite numeric control")
    return current, path[-1]


@dataclass(frozen=True, slots=True)
class ObservationParameterPrior:
    key: str
    paths: tuple[tuple[str | int, ...], ...]
    prior: NetworkScalarPrior
    preference: str = ""

    def __post_init__(self) -> None:
        if (
            not _name(self.key)
            or type(self.prior) is not NetworkScalarPrior
            or type(self.preference) is not str
            or self.preference != ""
            and not _name(self.preference)
            or type(self.paths) is not tuple
            or not 1 <= len(self.paths) <= 256
        ):
            raise ValueError("invalid observation parameter prior")
        for path in self.paths:
            if (
                type(path) is not tuple
                or not 2 <= len(path) <= 8
                or path[0] not in _SAMPLED_FIELDS
                or any(type(k) not in (str, int) or type(k) is int and k < 0 for k in path)
            ):
                raise ValueError(
                    "observation paths require an allowed stage and bounded field/index path"
                )
        if len(set(self.paths)) != len(self.paths):
            raise ValueError("duplicate observation parameter path")


@dataclass(frozen=True, slots=True)
class ObservationRegime:
    key: str
    template_json: str
    parameters: tuple[ObservationParameterPrior, ...] = ()

    def __post_init__(self) -> None:
        if (
            not _name(self.key)
            or type(self.template_json) is not str
            or len(self.template_json.encode()) > 256 * 1024
            or type(self.parameters) is not tuple
            or len(self.parameters) > 64
            or any(type(p) is not ObservationParameterPrior for p in self.parameters)
        ):
            raise ValueError("invalid bounded observation regime")
        raw = json.loads(self.template_json)
        if type(raw) is not dict:
            raise ValueError("observation template must be an object")
        template = cast(dict[str, Any], raw)
        if not set(template) <= _FIELDS or type(template.get("plan")) is not dict:
            raise ValueError("observation template fields differ")
        object.__setattr__(self, "template_json", _encode(template))
        if len({p.key for p in self.parameters}) != len(self.parameters):
            raise ValueError("duplicate observation parameter key")
        paths = [path for p in self.parameters for path in p.paths]
        if len(paths) > 1024 or len(set(paths)) != len(paths):
            raise ValueError("observation parameter targets overlap or exceed bounds")
        shared: dict[str, NetworkScalarPrior] = {}
        for parameter in self.parameters:
            for path in parameter.paths:
                _location(template, path)
            if parameter.preference:
                if (
                    parameter.preference in shared
                    and shared[parameter.preference] != parameter.prior
                ):
                    raise ValueError(
                        "shared observation preference requires identical scalar priors"
                    )
                shared[parameter.preference] = parameter.prior


@dataclass(frozen=True, slots=True)
class ObservationHyperprior:
    regimes: tuple[ObservationRegime, ...]
    probabilities: tuple[float, ...]
    version: str = "observation-hyperprior-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "observation-hyperprior-r0-v1"
            or type(self.regimes) is not tuple
            or not 1 <= len(self.regimes) <= 128
            or any(type(r) is not ObservationRegime for r in self.regimes)
            or len({r.key for r in self.regimes}) != len(self.regimes)
            or type(self.probabilities) is not tuple
            or len(self.probabilities) != len(self.regimes)
            or any(
                type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1
                for p in self.probabilities
            )
            or not math.isclose(math.fsum(self.probabilities), 1.0, rel_tol=0, abs_tol=1e-12)
        ):
            raise ValueError("observation regimes require explicit normalized probabilities")
        if len(_encode(asdict(self)).encode()) > 16 * 1024**2:
            raise ValueError("observation hyperprior exceeds 16 MiB")


@dataclass(frozen=True, slots=True)
class SampledObservationRegime:
    prior: ObservationHyperprior
    selected_index: int
    values: tuple[NetworkScalarValue, ...]
    realized_json: str
    initial: GeneratorSnapshot
    final: GeneratorSnapshot
    raw: tuple[RawDrawRecord, ...]
    version: str = "sampled-observation-regime-v1"

    def to_json(self) -> str:
        return _encode(asdict(self))

    @property
    def identity(self) -> str:
        return hashlib.sha256(self.to_json().encode()).hexdigest()


def sample_observation_regime(
    prior: ObservationHyperprior, *, rng: np.random.Generator
) -> SampledObservationRegime:
    """Select a regime and sample controls atomically, without seeing task rows.

    Paths sharing one parameter receive exactly the same value. Separate parameters
    with a common preference share a resolved hyperlaw but draw separate values.
    Physical/schema compatibility is the caller's observation compiler contract;
    an invalid realized request must fail, never trigger a hidden replacement draw.
    """
    if type(prior) is not ObservationHyperprior:
        raise ValueError("observation sampling requires a frozen hyperprior")
    capture = RawDrawLedger(limits=_RAW_LIMITS)
    with capture.transaction(rng) as (staged, ledger):
        initial = snapshot_generator(staged)
        index = int(
            ledger.draw(
                staged,
                owner=("observation-hyperprior",),
                role="regime",
                distribution="choice",
                shape=(),
                parameters=(("count", len(prior.regimes)), ("probabilities", prior.probabilities)),
            )
        )
        regime = prior.regimes[index]
        realized = cast(dict[str, Any], json.loads(regime.template_json))
        laws: dict[tuple[str, str], NetworkScalarLaw] = {}
        values: list[NetworkScalarValue] = []
        for parameter in regime.parameters:
            address = (
                ("shared", parameter.preference)
                if parameter.preference
                else ("private", parameter.key)
            )
            if address not in laws:
                laws[address] = resolve_scalar_law(
                    parameter.prior, staged, ledger, ".".join(address)
                )
            value = realize_scalar(laws[address], staged, ledger, parameter.key)
            values.append(value)
            for path in parameter.paths:
                container, key = _location(realized, path)
                if type(container[key]) is int:
                    if value.value != int(value.value) or abs(value.value) >= 2**53:
                        raise ValueError(
                            "sampled observation integer control is not exactly integral"
                        )
                    container[key] = int(value.value)
                else:
                    container[key] = value.value
        result = SampledObservationRegime(
            prior,
            index,
            tuple(values),
            _encode(realized),
            initial,
            snapshot_generator(staged),
            ledger.freeze(),
        )
        if len(result.to_json().encode()) > 32 * 1024**2:
            raise ValueError("sampled observation receipt exceeds 32 MiB")
    return result


def observation_hyperprior_from_dict(data: dict[str, Any]) -> ObservationHyperprior:
    try:
        fields = dict(data)
        raw = fields["regimes"]
        if type(raw) not in (list, tuple) or not 1 <= len(raw) <= 128:
            raise ValueError("observation regimes require a bounded array")
        regimes: list[ObservationRegime] = []
        for item in raw:
            regime = dict(item)
            parameters: list[ObservationParameterPrior] = []
            entries = regime.get("parameters", ())
            if type(entries) not in (list, tuple) or len(entries) > 64:
                raise ValueError("observation parameters require a bounded array")
            for entry in entries:
                parameter = dict(entry)
                scalar = dict(parameter["prior"])
                scalar["choices"] = tuple(scalar.get("choices", ()))
                parameter["prior"] = NetworkScalarPrior(**scalar)
                parameter["paths"] = tuple(tuple(path) for path in parameter["paths"])
                parameters.append(ObservationParameterPrior(**parameter))
            regime["parameters"] = tuple(parameters)
            regimes.append(ObservationRegime(**regime))
        fields["regimes"] = tuple(regimes)
        fields["probabilities"] = tuple(fields["probabilities"])
        return ObservationHyperprior(**fields)
    except (KeyError, TypeError) as error:
        raise ValueError("invalid observation hyperprior fields") from error


def sampled_observation_from_json(document: str) -> SampledObservationRegime:
    if type(document) is not str or len(document.encode()) > 32 * 1024**2:
        raise ValueError("sampled observation requires bounded JSON")
    raw = json.loads(document)
    if type(raw) is not dict:
        raise ValueError("sampled observation must be an object")
    fields = cast(dict[str, Any], raw)
    try:
        prior = observation_hyperprior_from_dict(fields["prior"])
        initial = GeneratorSnapshot(**fields["initial"])
        result = sample_observation_regime(prior, rng=initial.restore())
    except (KeyError, TypeError) as error:
        raise ValueError("invalid sampled observation fields") from error
    if result.to_json() != _encode(fields):
        raise ValueError("sampled observation differs from complete replay")
    return result
