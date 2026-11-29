"""Compile observation templates using replayed simulator channels as MNAR drivers."""

import json
from dataclasses import asdict, dataclass
from typing import Any, cast

from r0.modules.generation.lib.missingness_request import (
    ObservationRequest,
    observation_request_from_dict,
)
from r0.modules.priors import CausalLimits, TrainingTask, restore_observation_source
from r0.modules.priors.lib.simulator_driver import SimulatorDriver, extract_simulator_driver


def bind_simulator_observation(
    task: TrainingTask,
    driver: SimulatorDriver,
    template: dict[str, Any],
    *,
    limits: CausalLimits | None = None,
) -> ObservationRequest:
    """Resolve one source's original-row driver without accepting authored values.

    The complete existing observation pipeline remains available in the template.
    A bound request belongs to this source task; it is not a multi-source policy.
    """
    if template.get("latent") or template.get("latent_provenance") is not None:
        raise ValueError("simulator observation template must not supply a driver")
    values, provenance = extract_simulator_driver(task, driver, limits=limits)
    request = observation_request_from_dict(
        {
            **template,
            "latent": cast(list[float], cast(Any, values).tolist()),
            "latent_provenance": provenance,
        }
    )
    if request.plan.mode != "mnar-latent":
        raise ValueError("simulator observation requires latent missingness")
    # Compile the canonical representation too, preserving the public JSON path.
    return observation_request_from_dict(asdict(request))


@dataclass(frozen=True, slots=True)
class SimulatorObservationRequest:
    """A source-replayed driver policy, resolved independently for every task."""

    driver: SimulatorDriver
    template_json: str
    version: str = "simulator-observation-request-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "simulator-observation-request-v1"
            or type(self.driver) is not SimulatorDriver
            or type(self.template_json) is not str
            or len(self.template_json.encode()) > 256 * 1024
        ):
            raise ValueError("invalid simulator observation request")
        self._template("validation-only")

    def _template(self, provenance: str) -> ObservationRequest:
        template = json.loads(self.template_json)
        if type(template) is not dict:
            raise ValueError("simulator observation template must be an object")
        template = cast(dict[str, Any], template)
        if template.get("latent") or template.get("latent_provenance") is not None:
            raise ValueError("simulator observation template must not supply a driver")
        # Only metadata matching uses the placeholder. apply always reconstructs rows.
        return observation_request_from_dict(
            {**template, "latent": [0.0], "latent_provenance": provenance}
        )

    def apply(self, task: TrainingTask, limits: CausalLimits) -> TrainingTask:
        return bind_simulator_observation(
            task,
            self.driver,
            json.loads(self.template_json),
            limits=limits,
        ).apply(task, limits)

    def matches(self, record: dict[str, Any], limits: CausalLimits) -> bool:
        try:
            provenance = record["observation"]["driver_provenance"]
            if type(provenance) is not str or not provenance.startswith("simulator-driver-v1:"):
                return False
            receipt = json.loads(provenance.removeprefix("simulator-driver-v1:"))
            if receipt["driver"] != asdict(self.driver):
                return False
            return self._template(provenance).matches(record, limits)
        except (ValueError, TypeError, KeyError):
            return False

    def validate(self, task: TrainingTask, limits: CausalLimits) -> TrainingTask:
        if not self.matches(json.loads(task.recipe_json), limits):
            raise ValueError("observation differs from simulator request")
        source = restore_observation_source(task)
        bound = bind_simulator_observation(
            source, self.driver, json.loads(self.template_json), limits=limits
        )
        return bound.validate(task, limits)


def simulator_observation_request_from_dict(data: dict[str, Any]) -> SimulatorObservationRequest:
    fields = dict(data)
    try:
        fields["driver"] = SimulatorDriver(**fields["driver"])
        return SimulatorObservationRequest(**fields)
    except (TypeError, KeyError) as error:
        raise ValueError("invalid simulator observation fields") from error
