"""Replay one simulator-stage channel for source-bound observation drivers."""

import json
from dataclasses import asdict, dataclass
from typing import Any, cast

import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.converted_inspection import converted_steps
from r0.modules.priors.lib.functional_steps import functional_steps
from r0.modules.priors.lib.native_inspection import native_steps
from r0.modules.priors.lib.native_vector_inspection import native_vector_steps
from r0.modules.priors.lib.network_inspection import standalone_network_steps
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.simulator_driver_dispatch import replay_driver_envelope
from r0.modules.priors.lib.training_task import TrainingTask


@dataclass(frozen=True, slots=True)
class SimulatorDriver:
    """Explicit simulator trace address, never a supplied vector or target label."""

    node: str
    channel: int = 0
    version: str = "simulator-driver-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "simulator-driver-v1"
            or type(self.node) is not str
            or not 1 <= len(self.node) <= 256
            or not self.node.startswith(
                (
                    "root-",
                    "function-",
                    "causal-",
                    "readout-",
                    "network-",
                    "pipeline-",
                    "gp-binding-",
                    "gp-population",
                    "population-state-",
                    "intervention-",
                )
            )
            or type(self.channel) is not int
            or not 0 <= self.channel < 8192
        ):
            raise ValueError("invalid simulator driver stage or channel")


def extract_simulator_driver(
    task: TrainingTask, driver: SimulatorDriver, *, limits: CausalLimits | None = None
) -> tuple[torch.Tensor, str]:
    """Replay all original rows once; retain only the selected scalar channel.

    Returns a CPU float64 vector and canonical provenance JSON. The address can
    name an internal equation, root or converter stage. This does not assert that
    its information is statistically independent of observed predictors/targets.
    """
    if type(driver) is not SimulatorDriver:
        raise ValueError("simulator driver requires an explicit descriptor")
    limits = limits or CausalLimits()
    if type(limits) is not CausalLimits:
        raise ValueError("simulator driver requires explicit causal limits")
    if task.observation_truth is not None or task.inputs.device.type != "cpu":
        raise ValueError("simulator driver requires an unobserved CPU source task")
    rows = len(task.inputs)
    if not 1 <= rows <= 20000 or rows * 8 > limits.working_bytes:
        raise ValueError("simulator driver row buffer exceeds limits")
    record, card = json.loads(task.recipe_json), json.loads(task.mechanism_json)
    version = record["recipe"].get("version")
    selected: list[torch.Tensor] = []
    observed: dict[tuple[int, int], torch.Tensor] = {}
    functional = version in (
        "functional-causal-v1",
        "functional-causal-v2",
        "population-fitted-functional-causal-v1",
        "sampled-population-fitted-functional-causal-v1",
        "sampled-functional-graph-v1",
        "sampled-parent-graph-v1",
        "sampled-topology-graph-v1",
        "sampled-geometry-graph-v1",
        "sampled-hyperprior-graph-v1",
        "sampled-joint-hyperprior-graph-v1",
        "network-observation-recipe-v1",
    )
    observed_channels = tuple(tuple(ref) for ref in card.get("observed", ())) if functional else ()

    def capture(
        key: str,
        label: str,
        parents: list[str],
        formula: str,
        values: torch.Tensor,
        parameters: dict[str, Any],
    ) -> None:
        required = key == driver.node or (functional and key.startswith("readout-"))
        if not required:
            return
        if values.ndim == 0 or len(values) != rows:
            raise ValueError("simulator driver stage does not preserve original source rows")
        matrix = values.reshape(rows, -1)
        if key == driver.node:
            if driver.channel >= matrix.shape[1] or selected:
                raise ValueError("simulator driver channel missing or stage ambiguous")
            selected.append(matrix[:, driver.channel].detach().to(torch.float64).clone())
        if functional and key.startswith("readout-"):
            node = int(key.removeprefix("readout-"))
            for i, j in observed_channels:
                if i == node:
                    observed[i, j] = matrix[:, j].detach().clone()

    indices = range(rows)
    if replay_driver_envelope(task, record, card, indices, capture, limits=limits):
        pass
    elif functional:
        functional_steps(record, card, indices, capture, limits=limits)
        inputs = torch.stack([observed[i, j] for i, j in observed_channels], dim=1)
        if not torch.equal(inputs, task.inputs):
            raise ValueError("simulator source inputs differ from replay")
    elif version in ("native-causal-v1", "sampled-native-graph-v1"):
        native_steps(task, indices, capture, limits=limits)
    elif version in ("native-vector-causal-v1", "sampled-native-vector-graph-v1"):
        native_vector_steps(task, indices, capture, limits=limits)
    elif version in ("converted-causal-v1", "sampled-converted-graph-v1"):
        converted_steps(task, indices, capture, limits=limits)
    elif version == "standalone-network-v1":
        standalone_network_steps(task, indices, capture, limits=limits)
    else:
        raise ValueError(f"simulator driver replay is unsupported for {version!r}")
    if not selected or not bool(torch.isfinite(selected[0]).all()):
        raise ValueError("simulator driver stage missing or nonfinite")
    values = selected[0]
    provenance = encode(
        {
            "version": "simulator-driver-provenance-v1",
            "driver": asdict(driver),
            "source_task_id": task.source_task_id,
            "episode_id": task.episode_id,
            "recipe_fingerprint": record_fingerprint(record),
            "mechanism_fingerprint": record_fingerprint(card),
            "rows": rows,
            "row_order": "original-source-order",
            "values_fingerprint": record_fingerprint(cast(list[float], cast(Any, values).tolist())),
        }
    )
    return values, "simulator-driver-v1:" + provenance


def validate_simulator_driver(
    task: TrainingTask, values: torch.Tensor, provenance: str, *, limits: CausalLimits | None = None
) -> None:
    """Reconstruct from the source, rejecting edited values or provenance."""
    if type(provenance) is not str or len(provenance.encode()) > 16384:
        raise ValueError("invalid bounded simulator driver provenance")
    try:
        if not provenance.startswith("simulator-driver-v1:"):
            raise ValueError("invalid simulator driver provenance namespace")
        record = json.loads(provenance.removeprefix("simulator-driver-v1:"))
        driver = SimulatorDriver(**record["driver"])
    except (TypeError, KeyError, json.JSONDecodeError) as error:
        raise ValueError("invalid simulator driver provenance") from error
    expected, receipt = extract_simulator_driver(task, driver, limits=limits)
    if (
        provenance != receipt
        or values.dtype != torch.float64
        or values.device.type != "cpu"
        or values.shape != expected.shape
        or not torch.equal(values, expected)
    ):
        raise ValueError("simulator driver differs from source replay")
