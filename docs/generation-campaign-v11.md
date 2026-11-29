# V11: fresh source proposals in the broad campaign

`generator-campaign-candidate-v11` adds 180 explicit strata to V10's 1,432,
for 1,612 total. Earlier version definitions and their request controls are
preserved. V11 has its own plan identity and allocation; use a fresh output
directory and checkpoint, not a V10 directory.

```python
from r0.modules import generation as g, priors as p

plan = g.generator_campaign(
    version="generator-campaign-candidate-v11",
    total=100_000_000,
    minimum_per_stratum=1000,
    causal_limits=p.CausalLimits(parameters=8_000_000, working_bytes=1024**3),
)
```

This constructs a plan only. It neither runs 100M generators nor establishes
that 100M candidates will be accepted for training. Allocation preserves the
authored minimum for every stratum, then distributes the remainder through the
existing group/family/shape hierarchy. These are r0 portfolio weights, not
undisclosed paper mixture weights. The new top-level groups receive a share of
the budget, so old strata keep their controls but receive different counts.

## Added variety

The 36 I1 strata cross three mechanism policies (MLP, tree, mixed), causal and
noncausal operation, two shape regimes, and three class-count controls.
Compact shapes use row bounds `[16, 32)` (16–31 rows); larger shapes use
`[16, 256)` (16–255 rows) with logarithmic shape options. Their feature controls
are respectively `min_features=2, max_features=6` and
`min_features=2, max_features=32`. Context fractions span
0.25–0.75. Class-count controls are regression, maximum 2, and maximum 10;
classification labels describe a sampled class-count policy, not a guarantee
that every candidate has that many occupied classes. Logical batches have
256 candidates, groups of 4 and subgroups of 2. Whole-table retries retain
their source default cap of 100 with explicit final-candidate exhaustion.
Predictive filtering is disabled in these added cells; it remains configurable
through the underlying API and is not silently enabled as a quality guarantee.

The 144 I2 strata cross eight function families, three task types, three named
sampling modes (local/global/meta), and enabled/disabled graph eligibility
filtering. Families are linear, quadratic, random-feature GP, tree,
discretization, elementwise, MLP and product. Each uses sampled 2–8-node Cauchy
graphs, sampled root families, latent widths from `[1, 4)` (1–3 channels before
converter reservations),
32 rows, 16 context rows and two observed inputs. Multiclass tasks have three
output classes. Calibration uses 16 synthetic rows. Proposal exhaustion raises
instead of inventing a table; see [I2 qualifications](generation-i2-proposals.md).

These bounds are explicit campaign choices, not complete paper training
configurations. Other supported architectures, root/observation options,
larger shapes, interventions and beyond-paper mechanisms remain in earlier
strata or configurable through APIs. V11 is not an exhaustive Cartesian
product, nor does it yet include every newly implemented shared-fitting or
ordered-observation combination.

## Online and offline use

Use the same plan with the offline coverage writer or
`OnlineCoverageStream(plan, workers=1)`. The online stream interleaves exact
quotas and checkpoints only acknowledged candidates. See
[online coverage and recovery](generation-online-coverage.md).
Begin with a small bounded pilot and inspect failure, exhaustion, acceptance
and diversity summaries before increasing the budget. Per-table limits do not
establish safe concurrent memory use; extra workers need a measured pilot.

The new cells have a 180-second request deadline and 256 MiB archive limit.
Online streams require their consumer to enforce time and overall resource
limits. Small integration checks and successful plan construction do not
qualify 100M throughput, storage, downstream usefulness or hosted Colab recovery.
