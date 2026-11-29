"""Shared deterministic per-task seed receipt for generation and recipe verification."""

import hashlib
import json
from typing import Any

VERSION = "per-task-construction-v1"


def construction_identity(
    source: dict[str, Any], *, construction_seed: int, episode_seed: int, task_id: int
) -> dict[str, Any]:
    if any(
        type(v) is not int or not 0 <= v < 2**63 for v in (construction_seed, episode_seed, task_id)
    ):
        raise ValueError("per-task construction identities must be exact bounded integers")
    key = json.dumps([VERSION, construction_seed, episode_seed], separators=(",", ":")).encode()
    digest = hashlib.sha256(key).digest()
    mask = 2**63 - 1
    multiplier = (int.from_bytes(digest[:8], "little") & mask) | 1
    offset = int.from_bytes(digest[8:16], "little") & mask
    document = json.dumps(source, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {
        "version": VERSION,
        "construction_seed": construction_seed,
        "episode_seed": episode_seed,
        "task_id": task_id,
        "derived_seed": (multiplier * task_id + offset) & mask,
        "source_sha256": hashlib.sha256(document.encode()).hexdigest(),
    }
