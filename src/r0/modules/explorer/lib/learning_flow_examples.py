"""Small authored teaching contrasts generated through public source and observation APIs."""

import json
import math
from dataclasses import asdict, replace
from typing import Any

import numpy as np

from r0.modules import generation as g
from r0.modules import priors as p


def constant_source() -> p.FunctionalCausalRecipe:
    task = p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2)
    constant = p.FrozenNetworkFunction(
        2, (p.NetworkBlock((0,), (p.NetworkAffine(((0.0, 0.0), (0.0, 0.0)), (0.0, 2.0)),)),)
    )
    return p.FunctionalCausalRecipe(
        task,
        (
            p.FunctionalCausalNode((), constant, p.JointRootBase("gaussian", 2)),
            p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((0.0, 3.0),))),
        ),
        ((0, 0), (0, 1)),
        ((1, 0),),
    )


def learner_case(
    task: p.TrainingTask, sequence: p.ObservationSequence | None = None
) -> dict[str, Any]:
    context, query = int(task.context_indices[0]), int(task.query_indices[0])
    rows: list[dict[str, Any]] = []
    for index, role in ((context, "context"), (query, "query")):
        rows.append(
            {
                "index": index,
                "role": role,
                "inputs": [
                    float(v) if math.isfinite(float(v)) else None for v in task.inputs[index]
                ],
                "mask": [bool(v) for v in task.missing_mask[index]]
                if task.missing_mask is not None
                else [False] * task.inputs.shape[1],
                "label": float(task.targets[index]) if role == "context" else None,
            }
        )
    truth = task.observation_truth
    record = json.loads(task.recipe_json)
    request = {
        "recipe": record["recipe"],
        "seed": record["seed"],
        "start": record["task_id"],
        "count": 1,
        "group_size": 1,
        "max_seconds": 30,
        "max_bytes": 8 * 1024**2,
    }
    if sequence is not None:
        request["observation"] = asdict(
            g.OrderedObservationRequest.from_sequence(sequence, seed=29)
        )
    return {
        "learner_rows": rows,
        "episode_id": task.episode_id,
        "record_json": task.recipe_json,
        "run_request_json": json.dumps(request),
        "diagnostic_truth": {
            "query_label": float(task.targets[query]),
            "clean_inputs": [float(v) for v in truth.raw_inputs[query]]
            if truth is not None
            else None,
        },
    }


def append(
    parent: p.FunctionalCausalRecipe | p.InterventionChain,
    request: p.TypedInterventionPolicyRequest,
    basis: str = "current",
) -> p.InterventionChain:
    return p.sample_intervention_chain(
        parent,
        request,
        basis=basis,
        selection_rng=np.random.default_rng(3),
        value_rng=np.random.default_rng(5),
        calibration_rng=np.random.default_rng(7),
    )


def learning_flow_examples() -> dict[str, Any]:
    source = constant_source()
    clean = p.generate_task(source, seed=17, task_id=23)
    mask = p.MaskObservationStage(p.MissingnessPlan("mcar", (1,), probability=1.0))
    impute = p.ImputationObservationStage((p.ImputationSpec(1, "constant", value=0.0),))
    affine = p.MeasurementObservationStage(
        (p.MeasurementStage("affine", (1,), (("scale", 2.0), ("shift", 1.0))),)
    )
    clip = p.MeasurementObservationStage(
        (p.MeasurementStage("clip", (1,), (("lower", -1.0), ("upper", 3.0))),)
    )
    cases = {"clean": learner_case(clean)}
    for name, sequence in (
        ("masked", p.ObservationSequence((mask,))),
        ("imputed", p.ObservationSequence((mask, impute))),
        ("affine_clip", p.ObservationSequence((affine, clip))),
        ("clip_affine", p.ObservationSequence((clip, affine))),
    ):
        task = p.observe_sequence(clean, sequence, seed=29)
        p.validate_observation_sequence(task)
        cases[name] = learner_case(task, sequence)
    hard = p.TypedInterventionPolicyRequest(
        source,
        (1,),
        (p.InterventionPolicyLocation(0, channels=(1,)),),
        eligibility=(0,),
        count=1,
        mode="matched",
        bounds_lifecycle="source-reference-population",
        reference_rows=16,
        reference_seed=17,
        reference_task_id=23,
    )
    path = ("blocks", "0", "experts", "0", "bias")
    soft = replace(
        hard,
        kind="soft",
        locations=(),
        parameter_laws=(p.InterventionParameterLaw(0, path, "choice-r0", choices=(4.0,)),),
    )
    first = append(source, soft)
    current, origin = append(first, hard), append(first, hard, "origin")
    last = append(
        current,
        replace(
            soft,
            parameter_laws=(p.InterventionParameterLaw(0, path, "choice-r0", choices=(10.0,)),),
        ),
    )
    for name, chain in (
        ("basis_current", current),
        ("basis_origin", origin),
        ("clamp_then_soft", last),
    ):
        cases[name] = learner_case(p.generate_task(chain, seed=17, task_id=23))
    fit, calibrated, changed = fixed_fit_example(source)
    cases["fixed_fit_source"] = learner_case(calibrated)
    cases["fixed_fit_changed"] = learner_case(changed)
    return {
        "kind": "authored-r0-learning-flows-v1",
        "cases": cases,
        "fixed_fit": fit,
        "scope": (
            "Illustrative authored r0 examples; not paper sampling laws "
            "or evidence of training benefit."
        ),
    }


def fixed_fit_example(
    source: p.FunctionalCausalRecipe,
) -> tuple[dict[str, Any], p.TrainingTask, p.TrainingTask]:
    root = replace(source.nodes[0], function=p.FrozenLinearFunction(((1.0, 0.0), (0.0, 1.0))))
    base = replace(source, nodes=(root, source.nodes[1]))
    gp = p.GPRootDAGRecipe(
        p.realize_gp_columns(p.GPColumnRequest(rows=16), seed=47, task_id=59),
        base,
        (p.GPRootBinding(0, (0, 1)),),
    )
    fitted = p.calibrate_gp_root_dag(
        gp, calibration_rows=32, calibration_seed=61, calibration_task_id=67
    )
    change = p.CausalInterventionRecipe(
        base, (p.HardIntervention(0, channels=(1,), values=(2.0,), location="state_and_readout"),)
    )
    changed = p.generate_task(p.intervene_gp_root_dag(fitted, change), seed=47, task_id=59)
    original = p.generate_task(fitted, seed=47, task_id=59)
    return (
        {
            "raw_target": 6.0,
            "center": fitted.calibration.center[0],
            "scale": fitted.calibration.scale[0],
            "actual_target": float(changed.targets[0]),
            "fit_seed": 61,
            "fit_task_id": 67,
            "query_fit": False,
        },
        original,
        changed,
    )
