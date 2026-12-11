"""Export verified replay inventories into independently transferable training data."""

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from r0.modules.delivery.lib.compact_codec import read_compact_episode, read_episode, write_episode
from r0.modules.delivery.lib.contracts import Manifest, TaskSpec
from r0.modules.delivery.lib.prepared import open_prepared_inventory
from r0.modules.delivery.lib.report import write_json
from r0.modules.delivery.lib.source import DeliverySource
from r0.modules.episodes import CompactEpisode, Episode


def _file(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        sha = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"bytes": path.stat().st_size, "sha256": sha}


def _occupied(out: Path) -> int:
    return sum(p.stat().st_size for p in out.iterdir() if p.is_file())


def _write_metadata(path: Path, value: object, allowance: int) -> None:
    size = len(json.dumps(value, indent=2, sort_keys=True, allow_nan=False).encode()) + 1
    if _occupied(path.parent) + size > allowance:
        raise ValueError("compact inventory metadata exceeds storage allowance")
    write_json(path, value)


def _binding(manifest: Manifest, source_revision: str, learner_identity: str) -> dict[str, str]:
    if not source_revision or not learner_identity:
        raise ValueError("source and learner identities are required")
    return dict(
        version="compact-inventory-v1",
        manifest_identity=manifest.identity,
        source_revision=source_revision,
        learner_identity=learner_identity,
    )


def export_compact_inventory(
    manifest: Manifest,
    replay: Path,
    out: Path,
    *,
    source_revision: str,
    learner_identity: str,
    storage_bytes: int,
) -> dict[str, Any]:
    """Keep replay archives on CPU storage; export exact episodes for training.

    storage_bytes caps the compact output including staging, independently of
    the replay inventory. Both exist during export; neither is deleted here.
    """
    started = time.monotonic()
    if out.resolve() == replay.resolve():
        raise ValueError("compact and replay inventory directories must differ")
    binding = _binding(manifest, source_revision, learner_identity)
    out.mkdir(parents=True, exist_ok=True)
    binding_path = out / "inventory-binding.json"
    if binding_path.exists():
        if json.loads(binding_path.read_text()) != binding:
            raise ValueError("compact inventory identity mismatch")
    elif any(out.iterdir()):
        raise ValueError("cannot adopt unbound compact inventory")
    else:
        _write_metadata(binding_path, binding, storage_bytes)
    (out / "inventory.json").unlink(missing_ok=True)
    replay_receipt = json.loads((replay / "inventory.json").read_text())
    source = open_prepared_inventory(
        manifest,
        replay,
        source_revision=source_revision,
        learner_identity=learner_identity,
        storage_bytes=replay_receipt["bytes"],
        prefetch=1,
    )
    files: dict[str, Any] = {}
    per_family: dict[str, Any] = {}
    try:
        for spec in manifest.tasks:
            (episode,) = source.next_batch()
            if not isinstance(episode, Episode):
                raise TypeError("replay export requires the scalar episode reference")
            path = out / f"{spec.identity}.npz"
            occupied = _occupied(out)
            write_episode(path, episode, available_bytes=storage_bytes - occupied)
            files[path.name] = {
                **_file(path),
                "source_task_id": episode.source_task_id,
                "episode_id": episode.episode_id,
                "replay_archive": replay_receipt["files"][spec.identity + ".zip"],
            }
            row = per_family.setdefault(
                spec.stratum, {"datasets": 0, "bytes": 0, "max_dataset_bytes": 0}
            )
            row["datasets"] += 1
            row["bytes"] += files[path.name]["bytes"]
            row["max_dataset_bytes"] = max(row["max_dataset_bytes"], files[path.name]["bytes"])
            source.acknowledge()
        receipt = {
            **binding,
            "datasets": len(manifest.tasks),
            "files": files,
            "bytes": sum(item["bytes"] for item in files.values()),
            "replay_bytes": replay_receipt["bytes"],
            "replay_receipt": _file(replay / "inventory.json"),
            "export_seconds": time.monotonic() - started,
            "per_family": per_family,
        }
        _write_metadata(out / "inventory.json", receipt, storage_bytes)
        return receipt
    finally:
        source.close()


def open_compact_inventory(
    manifest: Manifest,
    out: Path,
    *,
    source_revision: str,
    learner_identity: str,
    storage_bytes: int,
    prefetch: int = 2,
    batch_datasets: int = 1,
    consumption_out: Path | None = None,
    tensor_path: bool = False,
) -> DeliverySource:
    """Verify independently of replay archives; decode with no generation fallback.

    Inventory bytes are immutable. Consumption events use separate run storage,
    defaulting to a sibling directory, outside the inventory storage allowance.
    """
    if type(tensor_path) is not bool:
        raise ValueError("tensor_path must be boolean")
    consumption_out = consumption_out or out.with_name(out.name + "-consumption")
    if (
        consumption_out.resolve() == out.resolve()
        or out.resolve() in consumption_out.resolve().parents
    ):
        raise ValueError("consumption evidence must be outside the compact inventory")
    receipt_path = out / "inventory.json"
    if not receipt_path.is_file():
        raise ValueError("missing completed compact inventory receipt")
    receipt = json.loads(receipt_path.read_text())
    if any(
        receipt.get(k) != v
        for k, v in _binding(manifest, source_revision, learner_identity).items()
    ):
        raise ValueError("compact inventory identity mismatch")
    expected = {spec.identity + ".npz" for spec in manifest.tasks}
    if receipt.get("datasets") != len(manifest.tasks) or set(receipt["files"]) != expected:
        raise ValueError("compact inventory manifest mismatch")
    occupied = _occupied(out)
    if occupied > storage_bytes:
        raise ValueError("compact inventory exceeds storage allowance")

    def verify(path: Path) -> dict[str, Any]:
        row = receipt["files"][path.name]
        if not path.is_file() or _file(path) != {key: row[key] for key in ("bytes", "sha256")}:
            raise ValueError("compact inventory content mismatch")
        return row

    for name in sorted(expected):
        verify(out / name)

    def read(spec: TaskSpec) -> Episode | CompactEpisode:
        path = out / (spec.identity + ".npz")
        started, cpu = time.monotonic(), time.thread_time()
        row = verify(path)
        hashed = time.monotonic()
        episode = read_compact_episode(path) if tensor_path else read_episode(path)
        decoded = time.monotonic()
        if (
            episode.source_task_id != row["source_task_id"]
            or episode.episode_id != row["episode_id"]
        ):
            raise ValueError("compact inventory episode identity mismatch")
        source.events.emit(
            "compact_read",
            key=spec.identity,
            bytes=row["bytes"],
            sha256=row["sha256"],
            seconds=decoded - started,
            hash_seconds=hashed - started,
            decode_seconds=decoded - hashed,
            cpu_seconds=time.thread_time() - cpu,
            tensor_path=tensor_path,
        )
        return episode

    source = DeliverySource(
        manifest,
        consumption_out,
        mode="saved",
        prepared_only=True,
        episode_reader=read,
        prefetch=prefetch,
        batch_datasets=batch_datasets,
        cache_bytes=storage_bytes,
        storage_bytes=storage_bytes,
    )
    return source
