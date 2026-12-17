"""A single inference model with validated config and non-pickle tensors."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .artifacts import weight_fingerprint
from .tabicl import TabICLv2, TabICLv2Config


def save_tabicl(net: TabICLv2, path: Path) -> None:
    meta = dict(format="r0-tabicl-v2-1", config=asdict(net.config), sha256=weight_fingerprint(net))
    with path.open("xb") as stream:
        np.savez(
            stream,
            metadata=json.dumps(meta),
            **{k: v.detach().cpu().numpy() for k, v in net.state_dict().items()},
        )


def load_tabicl(path: Path) -> TabICLv2:
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive["metadata"].item()))  # pyright: ignore[reportUnknownMemberType]
        if meta["format"] != "r0-tabicl-v2-1":
            raise ValueError("unrecognized TabICLv2 artifact")
        net = TabICLv2(TabICLv2Config(**meta["config"]), rng=torch.Generator().manual_seed(0))
        tensors = {k: torch.from_numpy(archive[k].copy()) for k in archive.files if k != "metadata"}  # pyright: ignore[reportUnknownMemberType]
        net.load_state_dict(tensors, strict=True)
    if weight_fingerprint(net) != meta["sha256"] or any(
        not bool(p.isfinite().all()) for p in net.parameters()
    ):
        raise ValueError("invalid TabICLv2 weights")
    return net.eval()
