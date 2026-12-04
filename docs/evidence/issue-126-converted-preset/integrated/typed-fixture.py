"""Prepare genuine typed archives for sidebar qualification."""

import json
from pathlib import Path

import numpy as np

from r0.modules import generation as g
from r0.modules import priors as p

root = Path("/tmp/r0-integrated-1f5c3e0b-browser-artifacts")
fixtures = []
functions = p.JointFunctionPrior(functions="lin", matrix=p.JointMatrixPrior(families=("gaussian",)))
roots = p.JointRootPrior(families=("gaussian",), function=functions)
for name, vocabulary in (
    ("binary", ("no", "yes")),
    ("multiclass", ("a", "b", "c")),
    ("regression", ()),
):
    batch = p.sample_typed_batch_graph_pass(
        p.ConvertedGraphRequest(
            p.AttachmentGraphPrior(nodes=3),
            ((),),
            vocabulary,
            rows=16,
            context_rows=8,
            calibration_rows=16,
            width_prior=p.JointWidthPrior(low=1, high=2),
            root_prior=roots,
            function_prior=functions,
            converter_prior=p.CategoricalConverterPrior(
                modes=("softmax_disc",), function=functions, embeddings=roots
            ),
        ),
        named_rng=np.random.default_rng(1),
        raw_rng=np.random.default_rng(2),
        calibration_rng=np.random.default_rng(3),
        fit_rng=np.random.default_rng(4),
    )
    source = p.TypedBatchGraphRecipe(batch, 37, 41)
    request = g.RunRequest(source, 37, 1, 30, 8_000_000, start=41, group_size=1)
    out = root / name
    result = g.run_guarded(request, out)
    assert result.returncode == 0, result.stderr
    archive = next(out.rglob("data-*.zip"))
    fixtures.append(
        {
            "archive": str(archive.relative_to(root)),
            "task_id": "41",
            "task_type": source.task.task_type,
            "classes": source.task.classes,
        }
    )
Path("/tmp/r0-integrated-1f5c3e0b-qualification/typed-fixtures.json").write_text(
    json.dumps(fixtures)
)
