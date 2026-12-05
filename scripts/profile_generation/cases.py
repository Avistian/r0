"""Frozen diagnostic workload: all catalog families, task kinds, and GPU reference routes."""

import importlib.util
from dataclasses import replace
from pathlib import Path

from r0.modules import generation as g
from r0.modules import priors as p


def cases(smoke=False):
    catalog = g.dataset_family_components()
    for name in sorted(catalog):
        if smoke and name != "analytic/linear":
            continue
        for kind, classes in (("regression", 0), ("binary", 2), ("multiclass", 3)):
            request = g.dataset_family_request(
                task=p.LinearRecipe(task_type=kind, classes=classes),
                shape=p.TabICLShapeOptions(
                    min_features=3,
                    max_features=3,
                    max_seq_len=16,
                    min_train_size=0.5,
                    max_train_size=0.5,
                ),
                mechanism=catalog[name]["mechanism"],
                seed=173,
                count=1,
                start={"regression": 0, "binary": 1, "multiclass": 2}[kind],
                max_seconds=20,
                max_bytes=8 * 1024**2,
            )
            yield name + "/" + kind, request, kind == "regression"
    if smoke:
        return
    location = Path(__file__).parents[1] / "qualify_gpu_generation/cases.py"
    spec = importlib.util.spec_from_file_location("qualification_cases", location)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name, recipe, _qualification in module.cases(Path(__file__).parents[2]):
        yield (
            "reference/" + name,
            g.RunRequest(recipe=recipe, seed=31, count=1, max_seconds=20, max_bytes=8 * 1024**2),
            True,
        )


def parallel_request(family, device, rows=256):
    request = g.dataset_family_request(
        task=p.LinearRecipe(),
        shape=p.TabICLShapeOptions(
            min_features=16,
            max_features=16,
            max_seq_len=rows,
            min_train_size=0.5,
            max_train_size=0.5,
        ),
        mechanism=g.dataset_family_components()[family]["mechanism"],
        seed=20261205,
        start=2000,
        count=8,
        group_size=8,
        max_seconds=45,
        max_bytes=32 * 1024**2,
    )
    return replace(request, device=device)
