"""Mitra v2 Table 2 outer law; component paper profiles remain unverified."""

import hashlib
import json
from typing import Any, cast

VERSION = "mitra-v2-classification-outer-r0-v1"
RECEIPT_VERSION = "mitra-v2-classification-selection-r0-v1"
SOURCE = "https://arxiv.org/html/2609.04540v1#S2.T2"
WEIGHTS = {
    "base-scm": 35,
    "hybrid-scm": 35,
    "decision-tree": 6,
    "extra-trees": 6,
    "gradient-boosting": 6,
    "random-forest": 6,
    "direct-random-forest": 6,
}
FAMILIES = {
    "decision-tree": "dt",
    "extra-trees": "extra_trees",
    "gradient-boosting": "gbdt",
    "random-forest": "rf",
}


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def validate_binding(role: str, request: dict[str, Any]) -> None:
    """Check inspectable structural identity, never certify a paper profile."""
    if request.get("sampling") is not None:
        raise ValueError("M2 binding cannot override its inspected recipe through sampling")
    recipe = request["recipe"]
    construction = request.get("construction")
    if role in FAMILIES or role == "direct-random-forest":
        version = (
            "direct-forest-task-request-r0-v1"
            if role == "direct-random-forest"
            else "mitra-task-request-r0-v1"
        )
        if construction is not None or recipe.get("version") != version:
            raise ValueError("M2 tree role requires its inspectable standalone request")
        plan = recipe["plan"]
        if role in FAMILIES and plan.get("family") != FAMILIES[role]:
            raise ValueError("M2 component family contradicts its declared role")
        if plan.get("task") != "classification":
            raise ValueError("M2 Table 2 applies only to classification")
    else:
        if construction is not None:
            controls = json.loads(construction["controls_json"])
            if controls.get("topology") not in (
                "network",
                "network-authored",
                "network-innovations",
            ):
                raise ValueError("M2 SCM binding requires an inspectable network construction")
            task = controls["task"]
        else:
            if recipe.get("version") not in (
                "functional-causal-v1",
                "functional-causal-v2",
                "standalone-network-v1",
                "standalone-network-innovations-v1",
            ):
                raise ValueError("M2 SCM binding requires an inspectable structural graph")
            task = recipe["task"]
        if task.get("task_type") not in ("binary", "multiclass"):
            raise ValueError("M2 Table 2 applies only to classification")


def _validate_contract(raw: dict[str, Any]) -> None:
    if (
        set(raw)
        != {"topology", "version", "task", "components", "require_fresh", "source_contract"}
        or raw.get("version") != VERSION
        or raw.get("topology") != "categorical-source"
        or type(raw.get("require_fresh")) is not bool
    ):
        raise ValueError("M2 outer contract fields or version differ")
    contract = raw["source_contract"]
    if (
        type(contract) is not dict
        or set(cast(dict[str, Any], contract)) != {"source", "status", "profiles"}
        or contract["source"] != SOURCE
        or contract["status"] != "caller-declared-unverified"
    ):
        raise ValueError("M2 contract must retain unverified component qualification")
    contract = cast(dict[str, Any], contract)
    entries = raw["components"]
    if (
        type(entries) is not list
        or len(cast(list[Any], entries)) != 7
        or {e["key"]: e["weight"] for e in cast(list[Any], entries)} != WEIGHTS
        or any(type(e["weight"]) is not int for e in cast(list[Any], entries))
    ):
        raise ValueError("M2 classification requires exactly the 35:35:6:6:6:6:6 law")
    profiles = contract["profiles"]
    if type(profiles) is not dict or set(cast(dict[str, Any], profiles)) != set(WEIGHTS):
        raise ValueError("M2 contract requires all seven caller declarations")
    profiles = cast(dict[str, Any], profiles)
    for entry in cast(list[Any], entries):
        profile = profiles[entry["key"]]
        if (
            type(profile) is not dict
            or set(cast(dict[str, Any], profile))
            != {"profile_id", "source_reference", "limitations"}
            or any(
                type(v) is not str or not v.strip() or len(v) > 4096
                for v in cast(dict[str, Any], profile).values()
            )
        ):
            raise ValueError(
                "M2 caller declarations require bounded nonempty limitations and provenance"
            )
        validate_binding(entry["key"], entry["request"])


def validate_contract(raw: dict[str, Any]) -> None:
    try:
        _validate_contract(raw)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("malformed M2 outer contract") from exc


def validate_m2_receipt(receipt: dict[str, Any]) -> dict[str, Any]:
    """Strip the qualified envelope for the unchanged categorical draw validator."""
    policy = receipt.get("policy")
    if type(policy) is not dict or len(canonical(policy).encode()) > 1024**2:
        raise ValueError("M2 receipt requires a bounded complete policy")
    policy = cast(dict[str, Any], policy)
    validate_contract(policy)
    if hashlib.sha256(canonical(policy).encode()).hexdigest() != receipt.get("policy_id"):
        raise ValueError("M2 receipt provenance differs from policy digest")
    if canonical(receipt.get("weights")) != canonical(sorted(WEIGHTS.items())):
        raise ValueError("M2 receipt weights differ from source contract")
    return {
        **{k: v for k, v in receipt.items() if k != "policy"},
        "version": "categorical-source-selection-r0-v1",
    }
