"""Requires Kumo argmax gate plus typed batch extraction; compares actual emissions."""

import json
from dataclasses import asdict

import numpy as np

from r0.modules import priors as p

if not hasattr(p, "kumo_categorical_converter_prior"):
    raise SystemExit("This combined-path probe requires the Kumo argmax gate PR as well as PR234.")

f = p.JointFunctionPrior(functions="lin", matrix=p.JointMatrixPrior(families=("gaussian",)))
prior = p.kumo_categorical_converter_prior(
    p.CategoricalConverterPrior(
        modes=("softmax_id",),
        function=f,
        embeddings=p.JointRootPrior(families=("gaussian",), function=f),
    ),
    stage=2,
)
request = p.ConvertedGraphRequest(
    p.AttachmentGraphPrior(nodes=3),
    (("a", "b", "c"), ()),
    ("no", "yes"),
    rows=16,
    context_rows=8,
    calibration_rows=16,
    width_prior=p.JointWidthPrior(1, 2),
    function_prior=f,
    root_prior=p.JointRootPrior(families=("gaussian",), function=f),
    converter_prior=prior,
    pipeline_prior=p.JointPipelinePrior(
        gaussian_noise=True,
        converter=p.JointNumericalConverterPrior(allow_kumaraswamy=False, allow_activation=False),
    ),
)
rows = []
for seed in range(8):
    graph = p.sample_typed_batch_graph_pass(
        request,
        **{
            name: np.random.default_rng(seed + i)
            for i, name in enumerate(("named_rng", "raw_rng", "calibration_rng", "fit_rng"))
        },
    )
    active = []
    for category in graph.categories:
        converter = category.fitted.converter
        if converter.version == "categorical-converter-source-argmax-v1":
            assert category.uniforms == ()
            assert list(category.categories) == np.argmax(category.scores, axis=1).tolist()
            active.append(
                {
                    "node": category.node,
                    "scores": category.scores,
                    "categories": category.categories,
                    "uniforms": category.uniforms,
                }
            )
    assert p.typed_batch_graph_pass_from_dict(json.loads(json.dumps(asdict(graph)))) == graph
    rows.append({"seed": seed, "active": active})
assert any(r["active"] for r in rows)
print(
    json.dumps(
        {
            "scope": (
                "Eight actual typed populations with Kumo gate; "
                "deterministic capture arithmetic and decoder replay."
            ),
            "rows": rows,
        },
        indent=2,
    )
)
