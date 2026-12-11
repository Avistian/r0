"""Non-executable tensor trees and immutable, hash-verified completed checkpoints."""

import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import uuid
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from numpy.typing import NDArray


def write_json(path: Path, value: object) -> None:
    with path.open("w") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment(device: str) -> dict[str, str]:
    root = Path(__file__).resolve().parents[3]
    h = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        h.update(str(path.relative_to(root)).encode())
        h.update(path.read_bytes())
    packages = {}
    for name in ("scipy", "scikit-learn", "xgboost-cpu", "lightgbm"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "NOT_INSTALLED"
    return {
        "dependencies": json.dumps(packages, sort_keys=True),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "source": h.hexdigest(),
        "device": device,
        "device_name": torch.cuda.get_device_name() if device == "cuda" else platform.machine(),
    }


def _encode(value: Any, tensors: dict[str, NDArray[Any]]) -> Any:
    if isinstance(value, torch.Tensor):
        key = f"tensor_{len(tensors)}"
        array = value.detach().cpu().numpy().copy()
        tensors[key] = array
        return {"tensor": key, "dtype": str(array.dtype), "shape": list(array.shape)}
    if isinstance(value, dict):
        mapping = cast(dict[Any, Any], value)
        return {"mapping": [[_encode(k, tensors), _encode(v, tensors)] for k, v in mapping.items()]}
    if type(value) in (tuple, list):
        return {
            "tuple" if isinstance(value, tuple) else "list": [
                _encode(v, tensors) for v in cast(list[Any], value)
            ]
        }
    if value is None or type(value) in (str, bool, int, float):
        return value
    raise ValueError(f"unsupported checkpoint value {type(value).__name__}")


def _decode(value: Any, tensors: dict[str, NDArray[Any]], used: set[str]) -> Any:
    if type(value) is not dict:
        if value is None or type(value) in (str, bool, int, float):
            return value
        raise ValueError("invalid checkpoint scalar")
    record = cast(dict[str, Any], value)
    if set(record) == {"tensor", "dtype", "shape"}:
        key = record["tensor"]
        array = tensors[key]
        if str(array.dtype) != record["dtype"] or list(array.shape) != record["shape"]:
            raise ValueError("checkpoint tensor metadata mismatch")
        if array.dtype.kind not in "biuf" or not bool(np.isfinite(array).all()):
            raise ValueError("checkpoint tensor is unsupported or nonfinite")
        used.add(key)
        return torch.from_numpy(array.copy())  # pyright: ignore[reportUnknownMemberType] -- torch stub
    if set(record) == {"mapping"}:
        pairs = [
            (_decode(k, tensors, used), _decode(v, tensors, used)) for k, v in record["mapping"]
        ]
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate checkpoint mapping key")
        return result
    if set(record) in ({"tuple"}, {"list"}):
        key = next(iter(record))
        items = [_decode(v, tensors, used) for v in record[key]]
        return tuple(items) if key == "tuple" else items
    raise ValueError("invalid checkpoint tree")


def save_checkpoint(root: Path, state: dict[str, Any]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    previous, _ = _completed_checkpoints(root)
    sequence = max((order[0] for order, _ in previous), default=0) + 1
    state = {**state, "checkpoint_sequence": sequence}
    name = f"step-{state['steps']:08d}-{uuid.uuid4().hex}"
    temporary, final = root / f".pending-{name}", root / name
    temporary.mkdir()
    arrays: dict[str, NDArray[Any]] = {}
    tree = _encode(state, arrays)
    write_json(temporary / "state.json", tree)
    with (temporary / "tensors.npz").open("wb") as stream:
        np.savez(stream, allow_pickle=False, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    write_json(
        temporary / "manifest.json",
        {
            "version": 1,
            "files": {name: digest(temporary / name) for name in ("state.json", "tensors.npz")},
        },
    )
    write_json(temporary / "complete.json", {"manifest": digest(temporary / "manifest.json")})
    # A rolling source may reclaim inputs after this returns. Make directory
    # entries durable as well as file contents before authorizing that boundary.
    descriptor = os.open(temporary, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    temporary.rename(final)
    # The first save may have created root and its ancestors. Persist their
    # naming entries too before a source is allowed to delete training inputs.
    for directory in (root, *root.resolve().parents):
        descriptor = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    # Only complete, validated recovery checkpoints participate in rotation.
    candidates, _ = _completed_checkpoints(root)
    for _, path in candidates[:-2]:
        if not (path / "published.json").exists():
            shutil.rmtree(path)
    return final


def load_checkpoint(path: Path) -> dict[str, Any]:
    try:
        marker = json.loads((path / "complete.json").read_text())
        if marker != {"manifest": digest(path / "manifest.json")}:
            raise ValueError("checkpoint completion hash mismatch")
        manifest = json.loads((path / "manifest.json").read_text())
        if manifest.get("version") != 1 or set(manifest.get("files", {})) != {
            "state.json",
            "tensors.npz",
        }:
            raise ValueError("unsupported checkpoint manifest")
        for name, expected in manifest["files"].items():
            if digest(path / name) != expected:
                raise ValueError("checkpoint content hash mismatch")
        with np.load(path / "tensors.npz", allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        used: set[str] = set()
        result = _decode(json.loads((path / "state.json").read_text()), arrays, used)
        if used != set(arrays) or not isinstance(result, dict):
            raise ValueError("checkpoint contains unexpected tensors or state")
        return cast(dict[str, Any], result)
    except (KeyError, TypeError, json.JSONDecodeError, FileNotFoundError) as error:
        raise ValueError(f"incomplete or invalid checkpoint: {path}") from error


def _completed_checkpoints(root: Path) -> tuple[list[tuple[tuple[int, int, str], Path]], list[str]]:
    candidates: list[tuple[tuple[int, int, str], Path]] = []
    rejected: list[str] = []
    for path in sorted(root.glob("step-*")):
        try:
            state = load_checkpoint(path)
            sequence, steps = state.get("checkpoint_sequence", 0), state["steps"]
            if type(sequence) is not int or sequence < 0 or type(steps) is not int or steps < 0:
                raise ValueError("invalid checkpoint ordering metadata")
            # Legacy saves have no sequence: use committed steps, never mutable mtimes.
            candidates.append(((sequence, steps, path.name), path))
        except (ValueError, OSError, KeyError) as error:
            rejected.append(f"{path}: {error}")
    return sorted(candidates), rejected


def resolve_checkpoint(path: Path) -> tuple[Path, list[str]]:
    if path.name.startswith("step-") or (path / "complete.json").exists():
        load_checkpoint(path)
        return path, []
    root = path / "checkpoints" if (path / "checkpoints").is_dir() else path
    candidates, rejected = _completed_checkpoints(root)
    if candidates:
        return candidates[-1][1], rejected
    raise ValueError(f"no complete valid checkpoint in {path}; rejected {rejected}")
