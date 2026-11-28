# Typed graph execution on actual dataset rows

`sample_typed_batch_graph_pass` samples topology, observation allocation, latent
widths, mechanisms and converters, then fits and executes every node on the same
actual population. Numerical and categorical variables can share a node. A child
fits its function to the final converted, noisy and importance-scaled states of
its parents. No independent ancestor population substitutes for those rows.

```python
from dataclasses import asdict
import numpy as np
from r0.modules import priors

functions = priors.JointFunctionPrior(
    functions="lin", matrix=priors.JointMatrixPrior(families=("gaussian",))
)
roots = priors.JointRootPrior(families=("gaussian",), function=functions)
request = priors.ConvertedGraphRequest(
    priors.AttachmentGraphPrior(nodes=3),
    vocabularies=(("red", "green", "blue"), ()),
    target_vocabulary=("no", "yes"),
    rows=16,
    context_rows=8,
    calibration_rows=16,
    width_prior=priors.JointWidthPrior(low=1, high=2),
    function_prior=functions,
    root_prior=roots,
    converter_prior=priors.CategoricalConverterPrior(
        modes=("neighbor_disc",),
        function=functions,
        embeddings=roots,
    ),
    pipeline_prior=priors.JointPipelinePrior(gaussian_noise=True),
)
result = priors.sample_typed_batch_graph_pass(
    request,
    named_rng=np.random.default_rng(0),
    raw_rng=np.random.default_rng(1),
    calibration_rng=np.random.default_rng(2),
    fit_rng=np.random.default_rng(3),
)
assert len(result.inputs) == len(result.targets) == 16
assert priors.typed_batch_graph_pass_from_dict(asdict(result)) == result
```

The input columns follow the requested vocabulary order; empty vocabularies mean
numerical variables. Categorical captures are zero-based indices into the declared
vocabulary. Targets retain their numerical values or category indices. Category
scores, probabilities and any sampling uniforms are available in `categories`.
The retained `nodes` expose fitted pipeline inputs, numerical readouts and final
states; `plan` records the allocation and sampled mechanism geometry.

All seven modes are supported: nearest identity/discretized/transformed/integer
representations and softmax identity/discretized/integer representations. The
converter captures categories before structural noise and node importance; its
representation propagates to descendants. Numerical capture semantics follow the
selected numerical converter policy. Softmax draws use the recorded raw stream.
Embeddings and biases remain separately sampled converter parameters, while
standardization and nearest centers use actual node rows.

`calibration_rows` must equal `rows`. Four caller streams publish atomically only
after complete admission and realization. The decoder checks metadata, original
row IDs and retained geometry before restoring those streams, reconstructs the
whole graph, and rejects changed states or category captures. The retained pass
uses `actual-typed-batch-graph-pass-v1`, distinct from independently calibrated
converted graphs. Numerical preprocessing and Gaussian structural noise are
supported; the separate innovation-prior extension is not accepted by this API.

This delivers graph inputs, target captures and replayable execution records.
TrainingTask/archive/resume integration for this typed pass remains pending,
as do subsequent-pass redraw and 100M coverage/performance qualification. The
numerical batch dataset path remains separately available. Focused evidence is
retained under the gitignored `docs/evidence/issue-28-typed-batch-graph/` directory.
