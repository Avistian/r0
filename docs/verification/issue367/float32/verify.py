"""Audit all 48 catalog families with local CPU generation, replay and archive reads."""

import csv
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from r0.modules import generation as g
from r0.modules import priors as p


class Audit(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.widened = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        if any(
            isinstance(v, torch.Tensor) and v.dtype == torch.float64 for v in tree_leaves(output)
        ):
            self.widened.add(str(func))
        return output


def verify(family, entry, folder):
    request = g.dataset_family_request(
        task=p.LinearRecipe(version="linear-fp32-v1", task_type="multiclass", classes=3),
        shape=p.TabICLShapeOptions(
            min_features=8, max_features=8, max_seq_len=128, min_train_size=0.5, max_train_size=0.5
        ),
        mechanism=entry["mechanism"],
        seed=173,
        count=1,
        causal_limits=p.CausalLimits(**entry["causal_limits"]),
    )
    with Audit() as audit:
        task = g.generate_requested_task(request, 0).task
    replay = g.generate_requested_task(request, 0).task
    path = folder / (family.replace("/", "-") + ".zip")
    g.save_group(path, [(0, task)], max_bytes=128 * 2**20)
    (loaded,) = g.load_group(path)
    for name in (
        "inputs",
        "scores",
        "probabilities",
        "targets",
        "context_indices",
        "query_indices",
        "missing_mask",
    ):
        value = getattr(task, name)
        for other in (loaded, replay):
            stored = getattr(other, name)
            if value is None:
                assert stored is None
            else:
                if value.is_floating_point():
                    assert value.dtype == torch.float32
                torch.testing.assert_close(value, stored, atol=0, rtol=0, equal_nan=True)
    return [
        family,
        *task.inputs.shape,
        str(task.inputs.dtype),
        str(task.scores.dtype),
        str(task.targets.dtype),
        "PASS",
        ",".join(sorted(audit.widened)),
    ]


if __name__ == "__main__":
    catalog = g.production_family_components()
    assert len(catalog) == 48
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "family",
            "rows",
            "features",
            "inputs",
            "scores",
            "targets",
            "replay_and_archive",
            "fp64_torch_ops",
        ]
    )
    with TemporaryDirectory() as folder:
        for family, entry in catalog.items():
            writer.writerow(verify(family, entry, Path(folder)))
            sys.stdout.flush()
