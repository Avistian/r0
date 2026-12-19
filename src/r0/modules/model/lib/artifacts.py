"""Portable fixed-parameter artifacts, without executable pickle payloads."""

import hashlib
import json
import platform
from dataclasses import asdict
from pathlib import Path
from typing import cast

import numpy as np
import torch

from r0.modules.episodes import Feature, PredictorView, Row
from r0.modules.model.lib.contracts import InputMask, Inspection, LearnerConfig
from r0.modules.model.lib.learner import TinyLearner


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def weight_fingerprint(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        digest.update(key.encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def save_learner(model: TinyLearner, path: Path) -> None:
    """Save a new immutable inference bundle. Training/optimizer state belongs to #32."""
    path.mkdir(parents=True, exist_ok=False)
    write_json(path / "config.json", asdict(model.config))
    arrays = {key: tensor.detach().cpu().numpy() for key, tensor in model.state_dict().items()}
    np.savez(path / "weights.npz", **arrays)
    write_json(
        path / "manifest.json",
        dict(
            format="r0-learner-v1",
            weights=weight_fingerprint(model),
            files={
                name: hashlib.sha256((path / name).read_bytes()).hexdigest()
                for name in ("config.json", "weights.npz")
            },
            torch=torch.__version__,
            python=platform.python_version(),
            dtype="float32",
        ),
    )


def load_learner(path: Path) -> TinyLearner:
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["format"] != "r0-learner-v1":
        raise ValueError("unsupported learner artifact format")
    for name in ("config.json", "weights.npz"):
        if hashlib.sha256((path / name).read_bytes()).hexdigest() != manifest["files"][name]:
            raise ValueError(f"artifact hash mismatch: {name}")
    model = TinyLearner(
        LearnerConfig(**json.loads((path / "config.json").read_text())),
        rng=torch.Generator().manual_seed(0),
    )
    with np.load(path / "weights.npz", allow_pickle=False) as archive:
        state = {key: torch.from_numpy(archive[key].copy()) for key in archive.files}  # pyright: ignore[reportUnknownMemberType]
    expected = model.state_dict()
    if state.keys() != expected.keys() or any(
        state[k].shape != expected[k].shape
        or state[k].dtype != expected[k].dtype
        or not bool(torch.isfinite(state[k]).all())
        for k in expected
    ):
        raise ValueError("invalid saved weight schema or values")
    model.load_state_dict(state, strict=True)
    if weight_fingerprint(model) != manifest["weights"]:
        raise ValueError("weight fingerprint mismatch")
    model.eval()
    return model


def load_predictor_view(path: Path) -> PredictorView:
    value = json.loads(path.read_text())
    features = tuple(
        Feature(f["name"], f["kind"], tuple(f.get("order", [])), f.get("unit"), f.get("timezone"))
        for f in value["features"]
    )
    return PredictorView(
        value["task_type"],
        features,
        tuple(Row(r["id"], tuple(r["values"])) for r in value["context"]),
        tuple(value["context_targets"]),
        tuple(Row(r["id"], tuple(r["values"])) for r in value["queries"]),
        tuple(value["classes"]),
        value["class_provenance"],
    )


def save_inspection(
    model: TinyLearner, view: PredictorView, path: Path, mask: InputMask | None = None
) -> Inspection:
    """Keep learner inputs separate from privileged generator/task scoring artifacts."""
    inspection = model.inspect(view, mask)
    path.mkdir(parents=True, exist_ok=False)
    save_learner(model, path / "model")
    write_json(path / "input.json", asdict(view))
    write_json(path / "mask.json", asdict(mask) if mask is not None else None)
    write_json(path / "preprocessing.json", inspection.preprocessing)
    prediction = inspection.prediction
    write_json(
        path / "prediction.json",
        dict(
            query_ids=prediction.query_ids,
            classes=prediction.classes,
            values=prediction.values.detach().cpu().numpy().tolist(),
            raw=prediction.raw.detach().cpu().numpy().tolist(),
            quantiles=None
            if prediction.quantiles is None
            else prediction.quantiles.detach().cpu().numpy().tolist(),
            levels=prediction.levels,
            target_location=prediction.target_location,
            target_scale=prediction.target_scale,
        ),
    )
    tensors = {key: tensor.cpu().numpy() for key, tensor in inspection.tensors.items()}
    np.savez(path / "tensors.npz", allow_pickle=False, **tensors)
    write_json(
        path / "tensor-index.json",
        {
            key: dict(shape=list(t.shape), dtype=str(t.dtype), first=t.flatten()[:8].tolist())
            for key, t in tensors.items()
        },
    )
    write_json(
        path / "manifest.json",
        dict(
            format="r0-inspection-v1",
            weights=weight_fingerprint(model),
            eval_mode=not model.training,
            threads=torch.get_num_threads(),
            device=str(model.numeric.weight.device),
            torch=torch.__version__,
            python=platform.python_version(),
            parameters=sum(p.numel() for p in model.parameters()),
            files={
                str(p.relative_to(path)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(path.rglob("*"))
                if p.is_file()
            },
        ),
    )
    return inspection


def replay_inspection(path: Path) -> Inspection:
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["format"] != "r0-inspection-v1":
        raise ValueError("unsupported inspection format")
    for name, digest in manifest["files"].items():
        target = (path / name).resolve()
        if not target.is_relative_to(path.resolve()):
            raise ValueError("invalid artifact path")
        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError(f"inspection hash mismatch: {name}")
    mask_data = json.loads((path / "mask.json").read_text())
    mask = (
        None
        if mask_data is None
        else InputMask(
            **{key: None if value is None else tuple(value) for key, value in mask_data.items()}
        )
    )
    model = load_learner(path / "model")
    inspection = model.inspect(load_predictor_view(path / "input.json"), mask)
    saved = json.loads((path / "prediction.json").read_text())
    expected = torch.tensor(
        cast(list[list[float]], saved["values"]), dtype=inspection.prediction.values.dtype
    )
    torch.testing.assert_close(inspection.prediction.values, expected, rtol=1e-5, atol=1e-6)
    return inspection
