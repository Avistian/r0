# Context-fitted quantile targets with an explicit domain gate

`SupportQuantileTargetPlan(source_domain, declaration, source_units)` adds an
opt-in regression target transform to both ordinary and ordered observation
requests. It fits the existing empirical quantile map on context targets only,
then applies that frozen map to context and query targets. Original targets remain
in privileged observation truth and are restored by the existing archive API.

This provides explicit components for L1.boundary.06–.07. It is an r0 task-adaptation
policy; the original source does not specify the calibration lifecycle or precise
remapping algorithm. It does not change generator defaults.

`source_domain` must be declared as `continuous`, `discrete` or `unknown`. Only
`continuous` may execute this regression adaptation. Both `discrete` and `unknown`
refuse before fitting; classification tasks refuse regardless of the declaration.
The nonempty `declaration` records the caller's source-domain basis. This is a
**semantic contract**, not an inference that floating-point values are continuous.
The caller must supply truthful domain metadata. Arbitrary generator-origin
inference and automatic clustered-target detection are not implemented.

The map places distinct context values at empirical midrank probabilities and
linearly interpolates between them. Ties remain tied; constant context maps its
single observed value to0.5. Values outside the context range map to0 or1. Thus the
map is order-preserving in the nondecreasing sense, but ties and out-of-range values
can collapse. No jitter is added and no claim of an exactly uniform distribution
is made for repeated values or unseen query observations.

```python
from r0.modules import generation as g
from r0.modules import priors as p

plan = p.SupportQuantileTargetPlan("continuous", "linear-generator-score", "source units")
observation = g.OrderedObservationRequest.from_sequence(
    p.ObservationSequence((p.TargetTransformObservationStage(plan),))
)
```

Attach `observation` to an existing `RunRequest`. The ordinary `ObservationRequest`
accepts the same plan as `target_transform`. Request decoding, source restoration,
archive validation and online generation use the same dispatch. The receipt binds
the declared domain, context indices, empirical knots/counts, calibration hash and
original target values. Query labels are mapped as supervised targets; they never
fit the mapping. Query-target mutations change their outputs and the value binding,
but leave the calibration receipt unchanged.

The [independent witness summary](examples/support-quantile-target/summary.json)
records a generated32-row task, a separate scalar interpolation oracle, saved/online
parity, original-target custody and retained refusals for both noncontinuous domain
claims. Reproduce with:

```sh
python scripts/run_check.py python scripts/verify_support_quantile_target.py \
  --out /tmp/target-quantile-witness-new
```

The complete local packet `/tmp/issue29-target-quantile-witness` retains the request,
archive, summary and production/driver hashes. Six focused tests additionally cover
literal tie/midrank/tail arithmetic, query-invariant fitting, constant context,
invalid context indices and both observation interfaces; five existing support
moment-transform tests remain green. No training or downstream benefit is measured.
