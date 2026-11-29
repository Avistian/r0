# Class-frequency campaign V6 and bounded pilot

`generator_campaign(version="generator-campaign-candidate-v6")` adds 128
frequency-adapted strata to V5's 244 cells. This is a candidate coverage plan,
not a complete production mixture. The default campaign version remains unchanged.
The [class-frequency contract](issue-28-class-frequencies.md) defines the adapted
labels, source identity, fit policies and non-conditional probability semantics.

The added grid crosses eight graph function families, first-pass/warm-up source
lifecycles, four Dirichlet profiles, and support/population calibration policies.
Profiles are binary sparse `(0.2, 0.2)`, binary concentrated `(10, 10)`, multiclass
sparse `(0.2, 0.2, 0.2)`, and multiclass asymmetric `(0.2, 0.5, 2)`. These are
explicit r0 choices. Every task constructs a fresh regression source before its
class-frequency adapter. Correlated continuation passes are not counted as extra
independent source tasks.

## Generation measurements

The local pilot generated two tasks in each of the 128 added strata, with 16 rows
and eight support rows per task. All 256 requested IDs committed successfully;
there were zero failed or pending IDs within these new cells. The earlier 244
cells were not rerun; their 488 pilot proposals remain pending in the full V6 plan.

| Measurement | Observed value |
| --- | ---: |
| Added strata | 128 |
| Saved datasets | 256 |
| Guarded wall time, summed across shards | 1,363.05 seconds |
| Generation loop wall time before final inspection | 1,374.46 seconds |
| Slowest two-task shard | 72.45 seconds |
| Archive count | 256 |
| Archive bytes | 83,985,473 |
| Maximum child-reported peak RSS | 681,455,616 bytes |

The host was aarch64, Python 3.12.3, NumPy 2.5.5 and Torch 2.15.0+cpu, with one
worker and numerical thread limits of one. Other verification jobs were running;
this is not an isolated hardware benchmark. The campaign/frequency implementation
checkpoint was `e79992c`; the pilot used the implementation checkout while later
unrelated diagnostics and observation maps were added. It is not an immutable
full-source acceptance run.

The original receipts, logs, plan and archives are retained under gitignored
`docs/evidence/issue-30-frequency-campaign/`. Exact-content indexing found **256 distinct observed-task signatures**, zero
duplicate excess, 4,096 rows and 2,048 query targets across the committed new
cells. The index is scoped to these archives; near duplicates and mechanism
equivalence remain `NOT_MEASURED`. Semantic replay and class-balance auditing completed for all 256 tasks:

| Retained outcome | Tasks |
| --- | ---: |
| Only one realized class | 49 |
| At least one declared class absent | 102 |
| Query contains a class absent from support | 34 |
| Support-only policy used query rows for fitting | 0 |
| Explicit population-fitting policy | 128 |

Mean query total variation from sampled Dirichlet masses was 0.20161. This is a
descriptive discrepancy for eight query rows, not a calibration test or quality
score. No filtering was applied. Missing/constant classes remain visible valid
outcomes; downstream usefulness is `NOT_MEASURED`. These counts motivate mixture
qualification rather than replacing failed or weak draws until results look easy.

## Scaling boundary

The two-task pilot does not qualify 128-task production shards. Its slowest shard
already used a substantial fraction of the declared 120-second guard. Set and
measure per-stratum shard sizes on the intended hardware before increasing the
run budget; changing a plan creates a separate run identity and output directory.
Keep timeouts, missing/constant classes and failed attempts in the accounting.
Do not silently resample until a balanced or easy task appears.

A 100M quota plan can be constructed without executing it, but sustained throughput,
storage capacity, Colab reset durability, sampled hyperprior coverage, near-duplicate
structure and downstream predictive benefit remain unqualified. No 100M runtime
forecast or full paper-method coverage claim follows from this pilot.
