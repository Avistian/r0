"""Versioned ordered observation adapter shared by offline and online generation."""

import json
import math
from dataclasses import dataclass, fields
from typing import Any, cast

import torch

from r0.modules.priors import (
    CausalLimits,
    MaskObservationStage,
    ObservationSequence,
    TrainingTask,
    observation_sequence_from_dict,
    observation_sequence_record,
    observe_sequence,
    restore_observation_source,
    validate_observation_sequence,
)
from r0.modules.priors.lib.gp_column_decoding import gp_fields
from r0.modules.priors.lib.representatives import encode, record_fingerprint


@dataclass(frozen=True, slots=True)
class OrderedObservationRequest:
    sequence_json: str
    seed: int = 30
    latent: tuple[float, ...] = ()
    latent_provenance: str | None = None
    version: str = "ordered-observation-request-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "ordered-observation-request-v1"
            or type(self.sequence_json) is not str
            or not 1 <= len(self.sequence_json) <= 1024**2
            or type(self.seed) is not int
            or not 0 <= self.seed < 2**63
            or type(self.latent) is not tuple
            or len(self.latent) > 20000
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in self.latent)
        ):
            raise ValueError("invalid ordered observation request")
        sequence = self.sequence()
        if encode(observation_sequence_record(sequence)) != self.sequence_json:
            raise ValueError("ordered observation controls require canonical JSON")
        masks = [s for s in sequence.stages if isinstance(s, MaskObservationStage)]
        if masks and masks[0].plan.mode == "mnar-latent":
            if (
                not self.latent
                or type(self.latent_provenance) is not str
                or not 1 <= len(self.latent_provenance.strip()) <= 2048
            ):
                raise ValueError("ordered latent mask requires authored row driver and provenance")
        elif self.latent or self.latent_provenance is not None:
            raise ValueError("unused ordered observation latent controls")

    @classmethod
    def from_sequence(
        cls,
        sequence: ObservationSequence,
        *,
        seed: int = 30,
        latent: tuple[float, ...] = (),
        latent_provenance: str | None = None,
    ):
        return cls(encode(observation_sequence_record(sequence)), seed, latent, latent_provenance)

    def sequence(self, limits: CausalLimits | None = None) -> ObservationSequence:
        data = json.loads(self.sequence_json)
        if type(data) is not dict:
            raise ValueError("ordered observation controls require an object")
        data = cast(dict[str, Any], data)
        cap = CausalLimits(**gp_fields(data["limits"], CausalLimits))
        return observation_sequence_from_dict(data, limits=limits or cap)

    @property
    def bound_provenance(self) -> str | None:
        if self.latent_provenance is None:
            return None
        digest = record_fingerprint((self.latent, self.latent_provenance))
        return f"ordered-row-driver-v1:{digest}:{self.latent_provenance}"

    def apply(self, task: TrainingTask, limits: CausalLimits) -> TrainingTask:
        self.__post_init__()
        sequence = self.sequence(limits)
        latent = torch.tensor(self.latent, dtype=torch.float64) if self.latent else None
        if self.latent_provenance is not None and self.latent_provenance.startswith(
            "simulator-driver-v1:"
        ):
            from r0.modules.priors.lib.simulator_driver import validate_simulator_driver

            assert latent is not None
            validate_simulator_driver(task, latent, self.latent_provenance, limits=limits)
        return observe_sequence(
            task, sequence, seed=self.seed, latent=latent, latent_provenance=self.bound_provenance
        )

    def matches(self, record: dict[str, Any], limits: CausalLimits) -> bool:
        self.__post_init__()
        sequence = self.sequence(limits)
        actual = record.get("observation")
        if type(actual) is not dict:
            return False
        actual = cast(dict[str, Any], actual)
        return (
            actual.get("version") == "r0-observation-sequence-v1"
            and encode(actual.get("sequence")) == encode(observation_sequence_record(sequence))
            and type(actual.get("seed")) is int
            and actual.get("seed") == self.seed
            and actual.get("latent_provenance") == self.bound_provenance
        )

    def validate(self, task: TrainingTask, limits: CausalLimits) -> TrainingTask:
        if not self.matches(json.loads(task.recipe_json), limits):
            raise ValueError("ordered observation differs from requested stage controls")
        validate_observation_sequence(task, limits=limits)
        source = restore_observation_source(task)
        if self.latent:
            assert task.observation_truth is not None
            actual = task.observation_truth.driver
            if actual is None or not torch.equal(
                actual, torch.tensor(self.latent, dtype=torch.float64)
            ):
                raise ValueError("ordered observation row driver differs from request")
        return source


def ordered_observation_request_from_dict(data: dict[str, Any]) -> OrderedObservationRequest:
    if type(data) is not dict:
        raise ValueError("ordered observation request must be object")
    values = dict(data)
    if "sequence" in values:
        if "sequence_json" in values:
            raise ValueError("provide sequence or sequence_json, never both")
        raw = values.pop("sequence")
        if type(raw) is not dict:
            raise ValueError("ordered sequence controls must be object")
        raw = cast(dict[str, Any], raw)
        cap = CausalLimits(**gp_fields(raw.get("limits", {}), CausalLimits))
        values["sequence_json"] = encode(
            observation_sequence_record(observation_sequence_from_dict(raw, limits=cap))
        )
    if set(values) - {f.name for f in fields(OrderedObservationRequest)}:
        raise ValueError("ordered observation request fields differ")
    latent = values.get("latent", ())
    if type(latent) not in (list, tuple) or len(latent) > 20000:
        raise ValueError("ordered latent driver must be bounded array")
    values["latent"] = tuple(latent)
    try:
        return OrderedObservationRequest(**values)
    except (KeyError, TypeError, AttributeError, OverflowError, RecursionError) as error:
        raise ValueError("malformed ordered observation request") from error
