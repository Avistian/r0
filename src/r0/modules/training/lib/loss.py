"""Query-only losses; target access remains outside learner inputs."""

import torch

from r0.modules.episodes import CompactEpisode, Episode
from r0.modules.model import Prediction


def query_loss(
    prediction: Prediction, episode: Episode | CompactEpisode, *, decoded: bool = False
) -> torch.Tensor:
    labels = dict(zip(episode.query_ids, episode.query_targets, strict=True))
    targets = [labels[identity] for identity in prediction.query_ids]
    if episode.task_type != "regression":
        indices = torch.tensor(
            [episode.classes.index(str(value)) for value in targets],
            device=prediction.raw.device,
            dtype=torch.long,
        )
        return torch.nn.functional.cross_entropy(
            prediction.raw[:, : len(episode.classes)].float(), indices
        )
    values = prediction.quantiles if decoded else prediction.raw.float()
    assert values is not None
    truth = torch.tensor([float(v) for v in targets], device=values.device, dtype=values.dtype)
    if not decoded:
        truth = (truth - prediction.target_location) / prediction.target_scale
    error = truth[:, None] - values
    levels = torch.tensor(prediction.levels, device=values.device, dtype=values.dtype)
    return torch.maximum(levels * error, (levels - 1) * error).mean()
