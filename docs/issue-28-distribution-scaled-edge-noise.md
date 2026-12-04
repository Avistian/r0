# Feature-distribution-scaled edge noise

[LimiX §4.1](https://arxiv.org/html/2509.03505v1#S4.SS1) describes edge noise
scaled to each feature distribution (`L1.graph.13`). The paper does not disclose
the statistic, noise law, or calibration lifecycle. `DistributionScaledEdgeRecipe`
implements an explicit r0 interpretation: a Gaussian edge innovation's relative
multiplier is multiplied by the empirical standard deviation of that edge's
mapped output, before the receiver's reducer. The finite-population statistic
uses denominator N (`ddof=0`). It is not a claim about a true population variance.

The calibration population is generated independently from the frozen source,
using a declared seed and row budget. It uses no delivered task's context or query
labels. New task IDs generate new observed populations but retain the same source
and calibration. To vary mechanisms or calibration, explicitly change the source
or calibration seed. This version calibrates against the source before the added
edge innovations; it does not recursively recalibrate against already-noised
ancestors. Converted sources use the actual descendant state representation.

Relative multipliers use the existing constant/uniform/log-uniform prior and
shared/node/edge/channel scopes. Scaling by the measured distribution can give
shared multipliers different absolute scales. Constant mapped outputs get zero
noise; there is no hidden floor. Nonfinite values and resource excesses refuse,
without clipping or retry. Multivariate joint-only parent functions are refused;
multiple parents require the existing explicit per-parent mappings.

All calibration edge outputs, empirical deviations, multipliers, expanded scales
and sampling provenance are retained. The wrapper retains the ordinary source's
target generation and posterior semantics. Bounded source inspection regenerates
and checks the complete record and task tensors. Metadata, calibration workspace
and expansion geometry are admitted before population generation.

```bash
python scripts/run_check.py python scripts/distribution_edge_walkthrough.py \
  --out /tmp/r0-distribution-edge-example
```

Six actual tasks across regression, binary and multiclass compare retained
statistics to independent scalar `math.fsum` calculations, then check saved/online
parity, source inspection and zero-work archive resume. Receipt:
`docs/examples/distribution-edge-noise/report.json`. Public tests also check
scale equivariance, a constant edge, categorical descendant states, tampering and
resource refusal. No training or downstream usefulness claim is made.
