# Actual-batch numerical pipeline fitting

`fit_batch_node_pipeline` fits numerical node preprocessing and converters on
exactly the caller-supplied float64 matrix. It returns a versioned `BatchPipelineFit`
with the actual values and digest, named plan/decisions, fitted pipeline, weights,
raw draws and both initial/final RNG snapshots. Single-row batches are valid;
there is no padding, replacement population or dependence on an independent
calibration-row setting.

This provides the fitting operation needed by the I2 incoming-batch lifecycle.
It is **not yet the whole-graph batch generator or subsequent-pass redraw loop**.
The caller owns matrix provenance and the shared named sampling scope. The receipt
proves what values were fitted and how; it does not by itself prove that those
values came from the intended graph ancestors.

```python
from dataclasses import asdict
import numpy as np
from r0.modules import priors

context = priors.JointSamplingContext(np.random.default_rng(7), mode="global")
plan = priors.sample_joint_pipeline(
    context,
    "node-0",
    width=2,
    groups=("x",),
    prior=priors.JointPipelinePrior(
        weight_family="uniform",
        l2_normalization=False,
        node_importance=False,
        converter=priors.JointNumericalConverterPrior(
            allow_kumaraswamy=False, allow_activation=False
        ),
    ),
)
actual = np.array([[2.0, 7.0], [4.0, 11.0], [9.0, 13.0]])
fit = priors.fit_batch_node_pipeline(
    plan,
    context.freeze(),
    actual,
    identity="incoming-node-0-batch-0",
    raw_rng=np.random.default_rng(8),
    fit_rng=np.random.default_rng(9),
)
assert np.array_equal(fit.calibration.sample, actual)
assert priors.batch_pipeline_fit_from_dict(asdict(fit)) == fit
```

The numerical sequence shares existing kernels: population-standard-deviation
normalization, RMS-normalized positive channel weights, optional frozen RMS row
normalization and identity/Kumaraswamy/standard-activation converters. The three
historical/corrected converter variants remain explicit. Node importance and
Gaussian scale stay in the retained plan; this operation does not emit structural
noise. Independently fitted graph APIs retain their existing behavior and records.
Non-Gaussian extension plans are not accepted by this source numerical fit API.

Fit admission checks plan/decision metadata, input geometry, retained values and
conservative working storage before consuming raw draws. Raw recording uses the
remaining aggregate allowance. A late fit or retained-record failure restores
both caller streams. Decoding checks metadata and matrix geometry before restoring
snapshot states, checks the value digest, and reconstructs the complete receipt.
Changing fitted transforms, raw draws or final snapshots fails replay.

Focused evidence under ignored `docs/evidence/issue-28-batch-pipeline-fit/` includes
literal NumPy standardization and weight equations across three RNG engines,
one-row and three-row batches, changed-input fits, late-failure rollback and
payload tampering. These are component checks, not latest-head full-suite or
100M qualification. Next integration must bind these fits to actual graph parent
outputs and distinguish first-fit state from later-pass redraws.

The [batch graph pass](issue-28-batch-graph-pass.md) now binds numerical pipeline
fits to actual parent outputs and retains emitted graph states/readouts. Dataset
archive integration and subsequent-pass redraw remain separate work.
