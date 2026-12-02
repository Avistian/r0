# Synthetic support shortcuts

`SupportShortcutPlan` / `SupportShortcutObservationStage` implement the declared
synthetic law in [O’Prior §2.3, equations 9–10](https://arxiv.org/html/2605.18971v1)
for OP.observation.47. The caller reserves continuous columns and explicitly sets
strength, signed query multiplier, Gaussian noise scale and normalization floor.

```text
z = (original_source_y - support_mean_y) / max(support_std_y, scale_floor)
x_shortcut[context] = strength * z + noise_scale * epsilon
x_shortcut[query]   = query_multiplier * strength * z + noise_scale * epsilon
```

Only context labels fit the mean and population standard deviation. The multiplier
in [-1,1] combines the paper's sign and attenuation controls. Independent standard
Gaussian noise is drawn for each row and selected column. Zero noise/strength and
constant support remain valid. The explicit floor is retained; no retries or
class-balancing repairs occur. Nonfinite output rolls back RNG state.

This is **synthetic label-conditioned generation**, not learner preprocessing or
a deployable feature transformer. Query labels explicitly determine synthetic query
features under this law. Therefore it must not be described as having no label
feedback into input construction. It is not used by selection, probes or adaptive
policies. The paper's broad leakage-safe prose does not override its explicit
synthetic equations; this implementation claims those equations only, not blanket
leakage safety or full source-profile equivalence.

The sequence always uses original source labels, even after a target-transform,
subgroup or noise stage changes observed targets. Original labels/inputs and the
fit indices/statistics, raw noise and driver binding remain in privileged observation
truth. The stage modifies only the reserved columns, preserves labels and schemas,
and composes with existing observation encoding/masking. CPU regression and
binary/multiclass tasks are supported. Classification uses integer indices in the
source class-vocabulary order as the explicit numeric driver; labels and vocabulary
stay unchanged. Source probabilities remain only in privileged observation truth
and restore with the source. Observed-task probabilities are cleared because the
new Y-conditioned features change the conditional distribution. This code-order
convention is an explicit adaptation, not recovered source semantics.

Run `scripts/support_shortcut_walkthrough.py --out /tmp/shortcut-demo` through
`scripts/run_check.py python`. The retained [receipt](examples/support-shortcuts/report.json)
contains the literal [-2,2,-3,-5] example, two real saved/online tasks and zero-new-task
resume. Focused checks additionally change query labels to prove fit/support
invariance (while query features deliberately change), reconstruct Gaussian noise,
retain constant support, and check malformed partitions and late-failure rollback.
Training usefulness and source mixture/default distributions remain unmeasured.
