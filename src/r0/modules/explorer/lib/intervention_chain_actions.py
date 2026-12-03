"""Saved chain actions bind the displayed parent and publish session state atomically."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from r0.modules.explorer.lib.construction import caller_limits
from r0.modules.explorer.lib.saved import run_saved_document
from r0.modules.priors.lib.representatives import record_fingerprint

if TYPE_CHECKING:
    from r0.modules.explorer.lib.session import ExplorerSession

GP_VERSIONS = {
    "gp-root-dag-v1",
    "gp-root-calibration-v1",
    "gp-root-calibration-query-v1",
    "gp-intervention-chain-r0-v1",
}
ROW_VERSIONS = {
    "recursive-population-graph-v1",
    "calibrated-population-graph-v1",
    "calibrated-population-query-v1",
    "row-population-chain-r0-v1",
}
CHAIN_VERSIONS = {
    "intervention-chain-r0-v1",
    "gp-intervention-chain-r0-v1",
    "row-population-chain-r0-v1",
    "population-xgboost-intervention-chain-r0-v1",
}
XGB_VERSIONS = {
    "population-xgboost-graph-v1",
    "sampled-population-xgboost-graph-v1",
    "population-xgboost-intervention-chain-r0-v1",
}
FITTED_VERSIONS = {
    "fitted-functional-causal-v1",
    "sampled-fitted-functional-causal-v1",
    "population-fitted-functional-causal-v1",
    "sampled-population-fitted-functional-causal-v1",
    "xgboost-fitted-functional-causal-v1",
    "sampled-xgboost-functional-causal-v1",
}
VERSIONS = {
    "functional-causal-v1",
    "functional-causal-v2",
    "native-causal-v1",
    "native-vector-causal-v1",
    "converted-causal-v1",
    "intervention-chain-r0-v1",
}


def chain_controls(record: dict[str, Any]) -> dict[str, Any]:
    if set(record) != {"recipe", "seed", "task_id", "execution"}:
        raise ValueError("Nested policies cannot discard observation or other source receipts.")
    recipe = record["recipe"]
    if recipe.get("version") not in (
        VERSIONS | GP_VERSIONS | ROW_VERSIONS | FITTED_VERSIONS | XGB_VERSIONS
    ):
        raise ValueError(
            "Nested policies support ordinary causal graphs. "
            "Sampled graph and observation wrappers remain unsupported."
        )
    row = recipe["version"] in ROW_VERSIONS
    gp = recipe["version"] in GP_VERSIONS
    xgb = recipe["version"] in XGB_VERSIONS
    source = (
        recipe["source"]
        if recipe["version"] in CHAIN_VERSIONS - {"intervention-chain-r0-v1"}
        else recipe
    )
    gp_original = source if source["version"] == "gp-root-dag-v1" else source.get("original")
    origin = gp_original["base"] if gp else recipe.get("origin", recipe)
    row_original = (
        source if source["version"] == "recursive-population-graph-v1" else source.get("original")
    )
    if row:
        origin = row_original["request"]["base"]
    if xgb:
        origin = source["base"]
    target = origin["target"]
    version = origin["version"]
    labels = (
        {target["node"]}
        if version == "converted-causal-v1"
        else {target[0]}
        if version in ("native-causal-v1", "native-vector-causal-v1")
        else {n for n, _ in target}
    )
    eligible = [i for i in range(len(origin["nodes"])) if i not in labels]
    if not eligible:
        raise ValueError(
            "No non-target node is available for the default policy; "
            "use an ordinary graph with a distinct upstream variable."
        )
    node = eligible[0]
    address: dict[str, Any] = {"node": node, "channels": [0]}
    if version in ("native-causal-v1", "native-vector-causal-v1"):
        address = {
            "node": node,
            "kind": "native-variable",
            "variable": 0,
            "location": "native-value",
        }
    elif version == "converted-causal-v1" and origin["nodes"][node]["converters"]:
        address = {
            "node": node,
            "kind": "capture",
            "capture": origin["nodes"][node]["converters"][0]["name"],
            "location": "representation_and_capture",
        }
    draft = {
        "profile": "explicit-typed-policy-r0-v1",
        "streams": ["3", "5", "7"],
        "kind": "hard",
        "mode": "matched",
        "bounds_lifecycle": "independent-calibration-r0",
        "reference_rows": 32,
        "count": 1,
        "eligibility": [node],
        "locations": [address],
    }
    if gp:
        draft.update(
            bounds_lifecycle="source-reference-population",
            reference_rows=origin["task"]["rows"],
            reference_seed=str(gp_original["source"]["seed"]),
            reference_task_id=str(gp_original["source"]["task_id"]),
        )
    if row:
        draft.update(
            bounds_lifecycle="source-reference-population",
            reference_rows=origin["task"]["rows"],
            reference_seed=str(row_original["seed"]),
            reference_task_id=str(row_original["task_id"]),
        )
    if origin["version"] in FITTED_VERSIONS or xgb:
        draft.update(
            bounds_lifecycle="source-reference-population",
            reference_rows=origin["task"]["rows"],
            reference_seed=str(record["seed"]),
            reference_task_id=str(record["task_id"]),
        )
    return {
        "kind": "row" if row else "gp" if gp else "xgboost" if xgb else "ordinary",
        "policy_json": json.dumps(draft, indent=2),
        "steps": [
            {
                "order": i + 1,
                "basis": s["basis"],
                "parent_id": s["parent_id"],
                "selected": s["policy"]["selected"],
            }
            for i, s in enumerate(recipe.get("steps", []))
        ],
    }


def chain_action(
    session: "ExplorerSession", action: str, data: dict[str, Any]
) -> dict[str, Any] | None:
    if action not in ("chain_controls", "chain_append", "chain_reset", "chain_replay"):
        return None
    if session.task is None:
        raise ValueError("Generate or open a dataset before using nested policies.")
    if data.get("expected_episode_id", session.task.episode_id) != session.task.episode_id:
        raise ValueError(
            "The active dataset changed. Reopen or replay the displayed dataset first."
        )
    record = json.loads(session.task.recipe_json)
    controls = chain_controls(record)
    if action == "chain_controls":
        return {"chain_controls": controls}
    if data.get("device", "cpu") != "cpu":
        raise ValueError("Nested policy generation currently supports CPU only.")
    request = {
        "seed": record["seed"],
        "start": record["task_id"],
        "count": 1,
        "group_size": 1,
        "max_seconds": data.get("max_seconds", 60),
        "max_bytes": data.get("max_bytes", 256 * 1024**2),
        "device": "cpu",
        "causal_limits": asdict(caller_limits(data)),
    }
    if action == "chain_append":
        if data.get("basis") not in ("origin", "current"):
            raise ValueError("Choose original or current parent as the sampling basis.")
        if type(data.get("policy_json")) is not str:
            raise ValueError("Policy settings must be JSON text.")
        request["construction"] = {
            "controls_json": json.dumps(
                {
                    "topology": "row-population-chain"
                    if controls["kind"] == "row"
                    else "gp-intervention-chain"
                    if controls["kind"] == "gp"
                    else "intervention-chain",
                    "parent_record": record,
                    "policy_json": data["policy_json"],
                    "basis": data["basis"],
                },
                allow_nan=False,
            ),
            "seed": 0,
        }
    else:
        if record["recipe"]["version"] not in CHAIN_VERSIONS:
            raise ValueError("Append a policy step before replaying or resetting a chain.")
        request["recipe"] = (
            record["recipe"]["source" if controls["kind"] in ("gp", "row", "xgboost") else "origin"]
            if action == "chain_reset"
            else record["recipe"]
        )
    previous = (
        session.task,
        session.archive,
        session.run,
        session.pair,
        session.edit,
        session.intervention,
    )
    try:
        session.task, session.archive, session.run = run_saved_document(session.output_dir, request)
        session.pair, session.edit, session.intervention = None, None, None
        return session.request("view", {})
    except Exception as error:
        (
            session.task,
            session.archive,
            session.run,
            session.pair,
            session.edit,
            session.intervention,
        ) = previous
        if isinstance(error, ValueError):
            detail = chain_failure_detail(session.output_dir, request)
            if detail:
                raise ValueError(
                    f"Policy generation failed: {detail}. The active parent is unchanged."
                ) from error
        raise


def chain_failure_detail(output: Path, request: dict[str, Any]) -> str | None:
    """Read only the bounded retained failure from this single-task request."""
    folder = output / record_fingerprint(request)
    for path in folder.glob("groups/*/*/failures-*.jsonl"):
        try:
            with path.open() as stream:
                row = json.loads(stream.readline(10000))
            detail = row.get("error")
            if type(detail) is str:
                return detail[:300]
        except (OSError, ValueError):
            continue
    return None
