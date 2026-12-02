# Sampled Kumo-style feature coarsening

`KumoCoarseningPlan` and `KumoCoarseningObservationStage` bind K1.boundary.04
into the existing ordered observation, archive and online paths. Stage 1 is off;
stages 2/3 draw one table gate with probability 0.1. Continuous columns are eligible.
The caller supplies the share interval, uniform level choices (2–8), probability
of equal-frequency versus rounding, and context/population calibration scope.

The [primary A.4 description](https://arxiv.org/html/2611.23001v1#A1.SS4) gives the
rate, level range and two transformation families. It does not specify these
sampling/calibration details. The implementation therefore names its adaptation:
share sampled uniformly, column count rounded up, columns drawn without replacement,
levels uniformly selected from the caller's tuple, and a per-column mode draw.

Equal-frequency uses linear empirical quantiles and right-side ties. Fixed-step
rounding uses the fitted minimum/maximum span divided into the requested number
of levels, nearest-even rounding and clipping to that span. Those rounding and
tie rules are explicitly authored. Constant/tied columns may realize fewer than
requested levels; the receipt retains both counts and never retries a valid weak
task. Context fitting never reads query values to choose thresholds; population
fitting explicitly uses all feature rows. Neither reads targets. Extreme finite
inputs are scaled before quantile/span arithmetic.

```python
plan = p.KumoCoarseningPlan(
    stage=2,
    fraction_bounds=(0.2, 0.8),
    levels=(2, 3, 4, 5, 6, 7, 8),
    equal_frequency_probability=0.5,
    fit_scope="context",
    rounding="support-span-nearest-even-clipped",
)
sequence = p.ObservationSequence((p.KumoCoarseningObservationStage(plan),))
request = g.OrderedObservationRequest.from_sequence(sequence, seed=30)
```

Gate-off/stage-off/no-eligible outcomes are retained, including the gate draw.
The existing sequence records all RNG boundaries, input/output bindings, fitted
controls and source custody. Applied coarsening clears observed classification
probabilities because the original raw-feature posterior is not generally the
posterior given a lossy coarsened feature. Original probabilities remain in
observation truth. No target, row split, or schema type is invented.

Validation: nine focused cases cover scalar bins/rounding, stage/table gates,
context isolation, constants, native schema eligibility, extreme finite inputs,
invalid controls, decoder/archive/online parity and probability custody. The
separate [14-case scalar witness](examples/kumo-coarsening/summary.json) retains
explicit arithmetic comparisons beyond pytest. Full `make check` is required;
smoke/eval-smoke remain NOT_RUN because T7/T12 commands have not landed.

The table percentage is the gate probability, not a guaranteed realized application
rate: stage, row, column eligibility and explicit admission outcomes remain visible.
