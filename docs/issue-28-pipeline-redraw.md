# Later-pass pipeline parameters with retained fits

`redraw_node_pipeline` redraws channel weights, Gaussian noise scale and whole-node
importance while retaining the original fitted standardization, L2 normalization
and numerical converters. It continues the existing named preference scope rather
than creating new meta preferences or discarding global caches. Raw channel-weight
noise/permutations or uniform entries still redraw in global mode.

```python
from dataclasses import asdict
import numpy as np
from r0.modules import priors

named = np.random.default_rng(14)
context = priors.JointSamplingContext(named, mode="global")
prior = priors.JointPipelinePrior(gaussian_noise=True)
plan = priors.sample_joint_pipeline(context, "first", width=3, groups=("x",), prior=prior)
fitted = priors.fit_batch_node_pipeline(
    plan,
    context.freeze(),
    np.arange(15, dtype=np.float64).reshape(5, 3),
    identity="first-rows",
    raw_rng=np.random.default_rng(11),
    fit_rng=np.random.default_rng(12),
)
redrawn = priors.redraw_node_pipeline(
    fitted.pipeline,
    prior,
    context.freeze_registry(),
    operation="second",
    named_rng=named,
    raw_rng=np.random.default_rng(99),
)
assert redrawn.pipeline.stages == fitted.pipeline.stages
assert redrawn.pipeline.l2 == fitted.pipeline.l2
assert redrawn.pipeline.converters == fitted.pipeline.converters
assert redrawn.sigma == plan.sigma  # global named scalar cache
assert priors.pipeline_redraw_from_dict(asdict(redrawn)) == redrawn
```

The returned pipeline contains new RMS-normalized channel weights and node
importance. Its separate `sigma` is the scale for the next structural-noise draw;
this operation does not itself generate rows or noise tensors. To continue again,
pass the returned registry, updated pipeline and advanced named/raw streams with
a new operation name. Reopening a completed operation is rejected, including
operations that originally consumed no named draws.

The receipt retains original and resulting pipelines, initial and final named
registries, the weight plan/vector, raw draws, stream snapshots and resource caps.
Replay reconstructs the operation and compares the complete receipt. Caller streams
publish atomically after the final admission check. Restoring a sampler scope with
`JointSamplingContext.from_registry` preserves bookkeeping without consuming RNG;
the enclosing replay receipt binds the supplied stream state. Scope restoration
alone does not prove that an arbitrary stream follows its recorded history.

The [source-law analysis](research/0028-node-pipeline-sampling-laws.md) explains the
transform-time requests and the distinction from first-fit preprocessing. This
component does not yet implement a whole later graph pass: root points/functions
also resample, descendant function and categorical-converter fits remain retained,
and fresh categorical uniforms/structural noise must be bound to the resulting
population. The first-pass numerical and typed dataset APIs remain separate.
Complete later-pass generation and `ensure_iid` warm-up semantics are still open.
