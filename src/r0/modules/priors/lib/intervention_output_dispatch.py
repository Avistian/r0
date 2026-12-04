"""One generation dispatch for surgical, sampled and chained causal policies."""

from r0.modules.priors.lib.causal_intervention_records import CausalInterventionRecipe
from r0.modules.priors.lib.intervention_chain_records import InterventionChain
from r0.modules.priors.lib.intervention_policy_records import SampledInterventionPolicy
from r0.modules.priors.lib.training_task import TrainingTask
from r0.modules.priors.lib.typed_policy_records import SampledTypedInterventionPolicy

INTERVENTION_TYPES = (
    InterventionChain,
    SampledTypedInterventionPolicy,
    SampledInterventionPolicy,
    CausalInterventionRecipe,
)


def generate_intervention_recipe(
    recipe: InterventionChain
    | SampledTypedInterventionPolicy
    | SampledInterventionPolicy
    | CausalInterventionRecipe,
    *,
    seed: int,
    task_id: int,
    device: str = "cpu",
) -> TrainingTask:
    if isinstance(recipe, InterventionChain):
        from r0.modules.priors.lib.intervention_chain_output import generate_intervention_chain

        return generate_intervention_chain(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, SampledTypedInterventionPolicy):
        from r0.modules.priors.lib.typed_policy_output import generate_typed_policy_task

        return generate_typed_policy_task(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, SampledInterventionPolicy):
        from r0.modules.priors.lib.intervention_policy_output import generate_policy_task

        return generate_policy_task(recipe, seed=seed, task_id=task_id, device=device)
    from r0.modules.priors.lib.causal_intervention_generation import generate_intervened

    return generate_intervened(recipe, seed=seed, task_id=task_id, device=device)
