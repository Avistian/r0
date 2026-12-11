"""Direct compact-file inference packing; query labels never enter learner input."""

from pathlib import Path

import torch

from r0.modules.delivery.lib.compact_codec import read_compact_episode
from r0.modules.model import LearnerConfig, PackedInput, pack_input


def read_packed(path: Path, config: LearnerConfig, device: torch.device) -> PackedInput:
    """Decode and validate the compact episode, then pack its inference-only view.

    This standalone primitive does not establish inventory receipt identity.
    Prepared/rolling sources retain their separate per-consumption checksum gate.
    """
    return pack_input(read_compact_episode(path).predictor_view(), config, device)
