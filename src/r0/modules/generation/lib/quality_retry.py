"""Opt-in bounded source rejection with archived attempts and deterministic identities."""

import hashlib
import json
from dataclasses import asdict, replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from r0.modules import priors as p
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.source_quality import SourceQualityPolicy, assess_source_quality
from r0.modules.priors.lib.tabicl_filter_decoding import tabicl_filter_from_dict

if TYPE_CHECKING:
    from r0.modules.generation.lib.requests import RunRequest

_VERSION = "source-quality-retry-r0-v1"


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def quality_controls(request: "RunRequest"):
    from r0.modules.generation.lib.requests import request_from_dict

    if request.construction is None:
        raise ValueError("quality retry requires construction controls")
    controls = json.loads(request.construction.controls_json)
    if set(controls) != {"topology", "version", "task", "source", "policy"} or (
        controls["topology"] != "source-quality-retry"
        or controls["version"]
        not in (_VERSION, "source-quality-retry-r0-v2", "source-quality-retry-r0-v3")
    ):
        raise ValueError("quality retry requires complete versioned controls")
    raw = controls["source"]
    if type(raw) is not dict:
        raise ValueError("quality source must be an object")
    raw = cast(dict[str, Any], raw)
    dynamic = controls["version"] in ("source-quality-retry-r0-v2", "source-quality-retry-r0-v3")
    if dynamic:
        from r0.modules.generation.lib.quality_sources import admit_dynamic_source

        admit_dynamic_source(raw)
    if not dynamic and (raw.get("construction") is not None or raw.get("observation") is not None):
        raise ValueError(
            "quality retry v1 requires fixed recipes or RecipeSampling; "
            "no nested construction/observation"
        )
    if raw.get("start", 0) != 0 or raw.get("count") != 1:
        raise ValueError("quality source template requires start0/count1")
    source = request_from_dict(raw)
    if source.observation is not None:
        from r0.modules.generation.lib.ordered_observation_request import OrderedObservationRequest

        if type(source.observation) is not OrderedObservationRequest:
            raise ValueError("dynamic quality supports only retained ordered observations")
    policy = SourceQualityPolicy(**controls["policy"])
    if request.device != "cpu" or source.device != "cpu" or request.observation is not None:
        raise ValueError("quality retry v1 requires CPU and no outer observation")
    if canonical(asdict(source.recipe)) != canonical(controls["task"]):
        raise ValueError("quality task differs from fixed source geometry")
    # Reject identity-bound emitted populations rather than secretly changing their identity.
    if type(source.recipe) not in (
        p.LinearRecipe,
        p.CausalRecipe,
        p.FunctionalCausalRecipe,
        p.NativeCausalRecipe,
        p.NativeVectorRecipe,
        p.ConvertedCausalRecipe,
    ):
        raise ValueError(
            "quality retry v1 requires an unbound scalar/causal/native/converted recipe "
            "or public family sampling"
        )
    return source, policy


def attempt_identity(request: "RunRequest", task_id: int, index: int) -> tuple[int, float]:
    assert request.construction is not None
    rng = np.random.default_rng(
        np.random.SeedSequence(
            [0x5155414C, request.construction.seed, request.seed, task_id, index]
        )
    )
    return int(rng.integers(0, 2**63)), float(rng.random())


def effective_source(request: "RunRequest", task_id: int, index: int):
    source, _ = quality_controls(request)
    seed, coin = attempt_identity(request, task_id, index)
    construction = source.construction
    if construction is not None:
        from r0.modules.generation.lib.quality_sources import addressed_construction

        construction = addressed_construction(source, request, task_id, index)
    return replace(
        source,
        construction=construction,
        seed=seed,
        start=task_id,
        count=1,
        max_seconds=request.max_seconds,
        max_bytes=request.max_bytes,
        causal_limits=request.causal_limits,
    ), coin


def _arrays(task: p.TrainingTask):
    return (
        task.inputs.numpy(),
        task.targets.numpy(),
        task.context_indices.numpy(),
        task.query_indices.numpy(),
    )


def generate_quality_retry(request: "RunRequest", task_id: int) -> p.TrainingTask:
    from r0.modules.generation.lib.quality_sources import fresh_quality_source

    _, policy = quality_controls(request)
    assert request.construction is not None
    project_observed = (
        json.loads(request.construction.controls_json)["version"] == "source-quality-retry-r0-v3"
    )
    attempts: list[dict[str, Any]] = []
    selected: p.TrainingTask | None = None
    limits = request.causal_limits or p.CausalLimits()
    for index in range(policy.max_attempts):
        source, coin = effective_source(request, task_id, index)
        projection_candidate = None
        try:
            task = fresh_quality_source(source, task_id)
            result = assess_source_quality(
                *_arrays(task), policy, attempt=index, retain_coin=coin, limits=limits
            )
            pending = {
                "source": json.loads(task.recipe_json),
                "coin": coin,
                "columns": result.columns,
                "reason": result.reason,
                "filter": None if result.filter_record is None else asdict(result.filter_record),
            }
            admit_function_metadata([*attempts, pending], limits)
            if len(canonical([*attempts, pending]).encode()) * 4 > min(
                limits.working_bytes, request.max_bytes
            ):
                raise ValueError("quality retained attempts exceed aggregate byte budget")
            if (
                task.observation_truth is not None
                and result.accepted
                and (project_observed or len(result.columns) != task.inputs.shape[1])
            ):
                projection_candidate = json.loads(
                    quality_output(
                        task,
                        make_receipt(request, task_id, policy, [*attempts, pending]),
                        allow_unprojected=True,
                    ).recipe_json
                )
                assert request.construction is not None
                if (
                    json.loads(request.construction.controls_json)["version"]
                    != "source-quality-retry-r0-v3"
                ):
                    raise ValueError(
                        "accepted observed source requires unsupported physical column projection"
                    )
                # Admit output before committing the accepted candidate. Any output
                # failure retains this candidate and the earlier rejected prefix.
                quality_output(task, make_receipt(request, task_id, policy, [*attempts, pending]))
                projection_candidate = None
        except (ValueError, RuntimeError, MemoryError) as error:
            from r0.modules.generation.lib.quality_failure import QualityRetryAborted

            prefix = (
                None
                if selected is None
                else json.loads(
                    quality_output(
                        selected, make_receipt(request, task_id, policy, attempts)
                    ).recipe_json
                )
            )
            evidence = {
                "version": "quality-aborted-attempts-v1",
                "request_sha256": hashlib.sha256(canonical(asdict(request)).encode()).hexdigest(),
                "seed": request.seed,
                "task_id": task_id,
                "attempt": index,
                "attempt_seed": source.seed,
                "exception_type": type(error).__name__,
                "message": str(error)[:4096],
                "prefix": prefix,
            }
            if projection_candidate is not None:
                evidence["version"] = "quality-aborted-projection-v2"
                evidence["projection_candidate"] = projection_candidate
            raise QualityRetryAborted(
                "source quality run aborted; retained preceding rejected candidates", evidence
            ) from error
        attempts.append(pending)
        selected = task
        if result.accepted:
            break
    assert selected is not None
    return quality_output(selected, make_receipt(request, task_id, policy, attempts))


def make_receipt(
    request: "RunRequest", task_id: int, policy: SourceQualityPolicy, attempts: list[dict[str, Any]]
) -> dict[str, Any]:
    return {
        "version": json.loads(request.construction.controls_json)["version"]
        if request.construction
        else _VERSION,
        "construction_seed": request.construction.seed if request.construction else None,
        "seed": request.seed,
        "task_id": task_id,
        "policy": asdict(policy),
        "attempts": attempts,
        "accepted": attempts[-1]["reason"] == "accepted",
        "exhausted": attempts[-1]["reason"] != "accepted",
    }


def quality_output(
    task: p.TrainingTask, receipt: dict[str, Any], *, allow_unprojected: bool = False
) -> p.TrainingTask:
    # On exhaustion, return the last valid source unchanged, explicitly NOT accepted.
    # Pruned finite-sample constants can still carry population information.
    # Clear source posteriors whenever any column is removed.
    selected = receipt["attempts"][-1]
    columns = selected["columns"] if receipt["accepted"] else list(range(task.inputs.shape[1]))
    if (
        task.observation_truth is not None
        and receipt["accepted"]
        and receipt["version"] == "source-quality-retry-r0-v3"
        and not allow_unprojected
    ):
        task = p.project_observation_columns(task, tuple(columns))
    record = json.loads(task.recipe_json)
    record["quality_retry"] = receipt
    if task.observation_truth is not None:
        if len(columns) != task.inputs.shape[1] and not allow_unprojected:
            raise ValueError(
                "accepted observed source requires unsupported physical column projection"
            )
        # Preserve the sequence's source binding, identities and full original truth.
        return replace(task, recipe_json=canonical(record))
    record["seed"], record["task_id"] = receipt["seed"], receipt["task_id"]
    identity = hashlib.sha256(canonical(record).encode()).hexdigest()
    card = {
        "family": "source_quality_retry",
        "accepted": receipt["accepted"],
        "exhausted": receipt["exhausted"],
        "attempt_count": len(receipt["attempts"]),
        "selected": json.loads(task.mechanism_json),
        "scientific_benefit": "NOT_MEASURED",
    }
    return replace(
        task,
        source_task_id=identity,
        episode_id=hashlib.sha256((identity + ":split").encode()).hexdigest(),
        recipe_json=canonical(record),
        mechanism_json=canonical(card),
        inputs=task.inputs[:, columns],
        feature_schema=tuple(task.feature_schema[i] for i in columns)
        if task.feature_schema
        else (),
        probabilities=None if len(columns) != task.inputs.shape[1] else task.probabilities,
    )


def quality_record_matches(
    record: dict[str, Any],
    request: "RunRequest",
    task_id: int,
    *,
    allow_prefix: bool = False,
    allow_unprojected: bool = False,
) -> bool:
    from r0.modules.generation.lib.quality_sources import replay_quality_source

    _, policy = quality_controls(request)
    receipt = record.get("quality_retry")
    if type(receipt) is not dict:
        return False
    receipt = cast(dict[str, Any], receipt)
    if set(receipt) != {
        "version",
        "construction_seed",
        "seed",
        "task_id",
        "policy",
        "attempts",
        "accepted",
        "exhausted",
    }:
        return False
    assert request.construction is not None
    if canonical(
        (
            receipt["version"],
            receipt["construction_seed"],
            receipt["seed"],
            receipt["task_id"],
            receipt["policy"],
        )
    ) != canonical(
        (
            json.loads(request.construction.controls_json)["version"],
            request.construction.seed,
            request.seed,
            task_id,
            asdict(policy),
        )
    ):
        return False
    attempts = receipt["attempts"]
    if type(attempts) is not list:
        return False
    attempts = cast(list[Any], attempts)
    if not 1 <= len(attempts) <= policy.max_attempts:
        return False
    limits = request.causal_limits or p.CausalLimits()
    admit_function_metadata(attempts, limits)
    if len(canonical(attempts).encode()) * 4 > min(limits.working_bytes, request.max_bytes):
        return False
    last = None
    for index, attempt in enumerate(attempts):
        if type(attempt) is not dict:
            return False
        attempt = cast(dict[str, Any], attempt)
        if set(attempt) != {
            "source",
            "coin",
            "columns",
            "reason",
            "filter",
        }:
            return False
        source, coin = effective_source(request, task_id, index)
        raw = attempt["source"]
        if canonical(coin) != canonical(attempt["coin"]):
            return False
        try:
            task = replay_quality_source(raw, source, task_id)
        except ValueError:
            return False
        x, y, c, q = _arrays(task)
        frozen = (
            None
            if attempt["filter"] is None
            else tabicl_filter_from_dict(
                attempt["filter"],
                x[c][:, attempt["columns"]].copy()
                if policy.context_only
                else x[:, attempt["columns"]].copy(),
                y[c] if policy.context_only else y,
                limits=limits,
            )
        )
        result = assess_source_quality(
            x,
            y,
            c,
            q,
            policy,
            attempt=index,
            retain_coin=coin,
            limits=limits,
            frozen_filter=frozen,
            replay=True,
        )
        if canonical((result.columns, result.reason)) != canonical(
            (attempt["columns"], attempt["reason"])
        ):
            return False
        if result.accepted and index != len(attempts) - 1:
            return False
        last = replace(task, recipe_json=canonical(raw))
    accepted = attempts[-1]["reason"] == "accepted"
    if (allow_prefix and accepted) or (
        not allow_prefix and not accepted and len(attempts) != policy.max_attempts
    ):
        return False
    if canonical((accepted, not accepted)) != canonical(
        (receipt["accepted"], receipt["exhausted"])
    ):
        return False
    assert last is not None
    return (
        canonical(record)
        == quality_output(last, receipt, allow_unprojected=allow_unprojected).recipe_json
    )


def source_quality_request(
    source: "RunRequest",
    policy: SourceQualityPolicy,
    *,
    retry_seed: int = 0,
    project_observed_columns: bool = False,
) -> "RunRequest":
    """Opt into quality retries; source run headers own count/IDs and resource limits."""
    from r0.modules.generation.lib.construction import GraphConstruction
    from r0.modules.generation.lib.requests import RunRequest

    if type(source) is not RunRequest or type(policy) is not SourceQualityPolicy:
        raise ValueError("quality request requires exact public source and policy records")
    if type(project_observed_columns) is not bool or (
        project_observed_columns and source.construction is None
    ):
        raise ValueError("observed quality projection requires an explicit dynamic source")
    policy.__post_init__()
    template = replace(source, count=1, start=0)
    controls = {
        "topology": "source-quality-retry",
        "version": (
            "source-quality-retry-r0-v3"
            if project_observed_columns
            else _VERSION
            if source.construction is None
            else "source-quality-retry-r0-v2"
        ),
        "task": asdict(source.recipe),
        "source": asdict(template),
        "policy": asdict(policy),
    }
    return replace(
        source,
        sampling=None,
        observation=None,
        construction=GraphConstruction(canonical(controls), retry_seed),
    )
