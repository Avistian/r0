# Explicit subgroup observations

`SubgroupObservationPlan` and `SubgroupObservationStage` implement the regression
component options OP.observation.40–45 from [O’Prior §2.2](https://arxiv.org/html/2605.18971v1).
This is a named r0 adaptation: the paper describes these effects but does not
publish their full probability laws or mixture weights. It is not a full O’Prior
profile or a demonstration of training usefulness.

The caller reserves one continuous observation column, which the operator replaces
with a categorical group ID. Original source values remain in observation truth.
This preserves table width; it does not append a new feature. The runnable fixture
reserves a nuisance column rather than overwriting either active signal column.

For group `g`, the target becomes:

```text
y_observed = y_source + intercept[g] + projection_scale * projection[g]
             + sum(interaction_weight[g,j] * x_source[j])
             + shock_scale[g] * shock[row]
```

Each row draws an integer ticket over the sum of explicit group weights. Equal
weights mean equal assignment probabilities, not fixed counts. Zero-weight and
unobserved groups keep their declared vocabulary. A projection is one standard
normal coefficient per group per task; volatility uses independent standard
normal row shocks. No input is derived from targets. The scalar projection and
Gaussian shock choices are explicit adaptations, not recovered source defaults.

The operation requires complete finite CPU float64 regression values and continuous
reserved/interaction columns. Apply it before masking, then use the existing
encoding stage when continuous-only model input is required. Classification effects
remain unsupported. Allocation checks precede copies/draws; a nonfinite result
raises and restores RNG state rather than clipping, rejecting weak tasks or retrying.

The sequence archive retains membership, counts, raw projection/shocks, target
deltas, input binding, schema and RNG states. It restores the original source and
rejects altered observed targets. Saved and online generation use the same path.

Run the retained walkthrough with:

```bash
python3 scripts/run_check.py python scripts/subgroup_observation_walkthrough.py --out /tmp/subgroup-demo
```

The checked-in [receipt](examples/subgroup-observations/report.json) records the
literal result `[17,19,21,23]`, preserves an absent group, and verifies two real
saved/online tasks and zero-new-task resume. Focused tests also independently
reconstruct projection/shock equations, test query-label changes leave inputs
unchanged, and prove late overflow rolls back RNG state. This is finite conditional
component evidence; source-profile equivalence and downstream difficulty are not
measured. No model is trained by the walkthrough.
