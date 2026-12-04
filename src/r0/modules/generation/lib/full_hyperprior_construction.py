"""Fresh addressed whole-mechanism priors shared by archive and online generation."""

import json
from dataclasses import asdict
from typing import Any

from r0.modules import priors as p
from r0.modules.generation.lib.construction import GraphConstruction
from r0.modules.priors.lib.joint_function_decoding import decode_function_prior
from r0.modules.priors.lib.representatives import record_fingerprint


def _controls(construction: GraphConstruction, limits: p.CausalLimits):
    fields = json.loads(construction.controls_json)
    if set(fields) not in (
        {"topology", "base", "priors", "calibration_rows"},
        {"topology", "base", "priors", "calibration_rows", "version"},
    ):
        raise ValueError("full hyperprior construction requires base, priors and calibration count")
    if fields["topology"] != "full-hyperprior-intervention" or type(fields["priors"]) is not list:
        raise ValueError("invalid full hyperprior constructor")
    base = p.recipe_from_dict(fields["base"], limits=limits)
    if type(base) is not p.FunctionalCausalRecipe:
        raise ValueError("full hyperprior source must be an authored functional graph")
    if len(fields["priors"]) > limits.nodes:
        raise ValueError("full hyperprior prior count exceeds limits")
    return (
        base,
        tuple(decode_function_prior(raw) for raw in fields["priors"]),
        fields["calibration_rows"],
        fields.get("version", "full-hyperprior-intervention-r0-v1"),
    )


def _seed(construction: GraphConstruction, seed: int, task_id: int) -> int:
    if any(type(v) is not int or not 0 <= v < 2**63 for v in (seed, task_id)):
        raise ValueError("full hyperprior construction requires bounded task identities")
    controls = json.loads(construction.controls_json)
    controls["base"]["task"] = {
        k: v for k, v in controls["base"]["task"].items() if k not in ("context_rows", "split")
    }
    return (
        int(
            record_fingerprint(
                ("full-hyperprior-construction-r0-v1", construction.seed, seed, task_id, controls)
            ),
            16,
        )
        % 2**63
    )


def construct_full_hyperprior(
    construction: GraphConstruction,
    limits: p.CausalLimits,
    *,
    seed: int,
    task_id: int,
) -> p.FullHyperpriorInterventionRecipe:
    base, priors, rows, version = _controls(construction, limits)
    return p.sample_full_hyperprior_intervention(
        base,
        priors,
        seed=_seed(construction, seed, task_id),
        calibration_rows=rows,
        version=version,
    )


def full_hyperprior_matches(
    record: dict[str, Any],
    construction: GraphConstruction,
    *,
    limits: p.CausalLimits,
    seed: int,
    task_id: int,
) -> bool:
    base, priors, rows, version = _controls(construction, limits)
    recipe = p.recipe_from_dict(record["recipe"], limits=limits)
    return (
        set(record) == {"recipe", "seed", "task_id", "execution"}
        and type(record["seed"]) is int
        and record["seed"] == seed
        and type(record["task_id"]) is int
        and record["task_id"] == task_id
        and isinstance(recipe, p.FullHyperpriorInterventionRecipe)
        and recipe.seed == _seed(construction, seed, task_id)
        and recipe.base == base
        and recipe.priors == priors
        and recipe.calibration_rows == rows
        and recipe.version == version
        and json.loads(json.dumps(asdict(recipe))) == record["recipe"]
    )
