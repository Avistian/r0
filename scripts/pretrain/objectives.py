"""Loss measurements on fresh, synthetic CPU challenges for the following segment."""

import numpy as np
import torch
from graph_supply import learner
from rehearsal.next_run.targets import BOUND


@torch.inference_mode()
def measure(example, classes, raw):
    """Use the same CE or bounded pinball objective as training, one table at a time."""
    target = np.asarray(example.labels)
    if (
        target.ndim != 1
        or not len(target)
        or not np.isfinite(target).all()
        or classes not in (0, *range(2, 11))
        or raw.shape != (len(target), 10 if classes else 999)
        or raw.device.type != "cpu"
        or not torch.is_floating_point(raw)
        or not torch.isfinite(raw).all()
    ):
        raise ValueError("invalid calibration prediction")
    if classes:
        y = np.asarray(example.support)
        if any(
            t.ndim != 1
            or not t.size
            or t.dtype.kind not in "iu"
            or t.min() < 0
            or t.max() >= classes
            for t in (target, y)
        ):
            raise ValueError("invalid calibration class")
        prior = (np.bincount(y, minlength=classes) + 0.5) / (len(y) + classes * 0.5)
        baseline = float(-np.log(prior[target]).mean())
        labels = target.astype(np.int64)
        bounded = 0
    else:
        if not np.isfinite([example.location, example.scale]).all() or example.scale <= 0:
            raise ValueError("invalid calibration scale")
        z = (target.astype(np.float64) - example.location) / example.scale
        if not np.isfinite(z).all():
            raise ValueError("invalid calibration target")
        labels = np.clip(z, -BOUND, BOUND).astype(np.float32)
        bounded = int(np.sum(np.abs(z) > BOUND))
        baseline = float(np.abs(labels.astype(np.float64)).mean() / 2)
    loss = learner.loss(raw.float()[None], torch.from_numpy(labels)[None]).item()
    if not np.isfinite(loss) or loss < 0:
        raise ValueError("invalid calibration loss")
    return dict(loss=loss, baseline=baseline, bounded=bounded)
