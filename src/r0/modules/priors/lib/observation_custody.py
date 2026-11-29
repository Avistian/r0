"""Replay extra observation selection and simulator-driver custody."""

from typing import TYPE_CHECKING, Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.observation_restore import restore_observation_buffers
from r0.modules.priors.lib.observation_sampling_custody import validate_observation_sampling

if TYPE_CHECKING:
    from r0.modules.priors.lib.training_task import TrainingTask


def validate_observation_custody(
    task: "TrainingTask", record: dict[str, Any], source: dict[str, Any]
) -> None:
    validate_observation_sampling(task, record, source)
    provenance = record.get("driver_provenance")
    if type(provenance) is not str or not provenance.startswith("simulator-driver-v1:"):
        return
    from r0.modules.priors.lib.simulator_driver import validate_simulator_driver

    truth = task.observation_truth
    if record["plan"]["mode"] != "mnar-latent" or truth is None or truth.driver is None:
        raise ValueError("simulator provenance requires a latent missingness driver")
    validate_simulator_driver(
        restore_observation_buffers(task),
        truth.driver,
        provenance,
        limits=CausalLimits(**record["limits"]),
    )
