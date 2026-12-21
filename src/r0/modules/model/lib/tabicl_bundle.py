"""A single inference model with validated config and non-pickle tensors."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .artifacts import weight_fingerprint
from .tabicl import TabICLv2
from .tabicl_config import TabICLv2Config


def _metadata(net: TabICLv2) -> dict[str, object]:
    config = asdict(net.config)
    weights = weight_fingerprint(net)
    if net.config.trunk == "tabicl":
        # Preserve the released format and its original defaults.
        del config["trunk"]
        return dict(format="r0-tabicl-v2-1", config=config, sha256=weights)
    # Interleaved and sequential attention have identical parameter names and shapes.
    recipe = json.dumps(config, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256((weights + recipe).encode()).hexdigest()
    return dict(format="r0-tabicl-v2-2", config=config, sha256=digest)


def save_tabicl(net: TabICLv2, path: Path) -> None:
    meta = _metadata(net)
    with path.open("xb") as stream:
        np.savez(
            stream,
            metadata=json.dumps(meta),
            **{k: v.detach().cpu().numpy() for k, v in net.state_dict().items()},
        )


def load_tabicl(path: Path) -> TabICLv2:
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive["metadata"].item()))  # pyright: ignore[reportUnknownMemberType]
        if meta["format"] not in ("r0-tabicl-v2-1", "r0-tabicl-v2-2"):
            raise ValueError("unrecognized TabICLv2 artifact")
        if meta["format"] == "r0-tabicl-v2-1" and "trunk" in meta["config"]:
            raise ValueError("unexpected TabICLv2 trunk")
        net = TabICLv2(TabICLv2Config(**meta["config"]), rng=torch.Generator().manual_seed(0))
        tensors = {k: torch.from_numpy(archive[k].copy()) for k in archive.files if k != "metadata"}  # pyright: ignore[reportUnknownMemberType]
        net.load_state_dict(tensors, strict=True)
    if _metadata(net)["sha256"] != meta["sha256"] or any(
        not bool(p.isfinite().all()) for p in net.parameters()
    ):
        raise ValueError("invalid TabICLv2 weights")
    return net.eval()
