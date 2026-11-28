# Categorical converter fits on actual batch rows

`fit_batch_categorical_converter` fits all seven categorical converter modes to
the exact supplied float64 population. It never synthesizes or pads that input.
Nearest modes select centers by a retained permutation of those rows. For
`neighbor_func`, the post-function fit retains selected-center repetitions with
their original row multiplicity. Softmax modes fit standardization on those rows
while sampling their declared category embeddings and biases separately.

```python
from dataclasses import asdict
import numpy as np
from r0.modules import priors

context = priors.JointSamplingContext(np.random.default_rng(2))
plan = priors.sample_categorical_converter(
    context,
    "category",
    vocabulary=("a", "b", "c"),
    calibration_rows=5,
    prior=priors.CategoricalConverterPrior(modes=("neighbor_disc",)),
)
values = np.arange(5 * plan.width, dtype=np.float64).reshape(5, plan.width)
fitted = priors.fit_batch_categorical_converter(
    plan,
    context.freeze(),
    values,
    name="category",
    identity="actual-node-rows",
    raw_rng=np.random.default_rng(31),
    calibration_rng=np.random.default_rng(32),
    fit_rng=np.random.default_rng(33),
)
assert fitted.realization.calibration.sample == tuple(map(tuple, values))
assert priors.batch_categorical_fit_from_dict(asdict(fitted)) == fitted
```

The outer record uses `actual-batch-category-fit-v1`; the realization uses
`actual-batch-category-converter-realization-v1`. The existing independent fit
retains its original version and default behavior. The shared plan's historical
`calibration_rows` field specifies the exact supplied row count here; it does not
instruct the fitter to create an independent population.

The record includes the input digest, owned named decisions, fitted converter,
center permutation, embedding/weight/post-function receipts, raw draws and all
three initial/final RNG states. Replay checks geometry, caller limits and the
input digest before restoring RNGs, then reconstructs and compares the complete
record. Resource admission covers the input and replay copies, categorical
workspace and retained metadata. Invalid input or a late failure leaves all
caller streams unchanged.

The categorical component is integrated in
[`sample_typed_batch_graph_pass`](issue-28-typed-batch-graph.md), including channel
allocation, captures and descendant state propagation. The numerical
`sample_batch_graph_pass` remains a separate API. Subsequent-pass parameter redraw is implemented by
[whole-graph continuation](issue-28-batch-continuation.md), with dataset delivery
through the [warm-up recipe](issue-28-warmup-datasets.md). Statistical coverage
qualification remains open.
