# V10 joint observation and population-fit coverage

Select `generator-campaign-candidate-v10` to extend V9's 1,376 cells with 56
explicit source/observation combinations: **1,432 cells** in total. V1 remains
the API default, and existing V1–V9 requests and identities remain unchanged.
V10 is an explicit r0 allocation policy, not a paper's mixture or a claim of
production readiness.

```python
from r0.modules import generation as g

plan = g.generator_campaign(
    version="generator-campaign-candidate-v10",
    total=2864,
    minimum_per_stratum=2,
    shard_size=2,
)
print(g.planned_coverage(plan))
```

This plans two attempts per cell. It does not launch the complete pilot. For a
100M plan, set `total=100_000_000` and choose floors and shard limits after measuring
representative runs. The default floor of 1,000 reserves 1,432,000 attempts before
hierarchical residual allocation. Failures remain visible; they do not silently
move to an easier cell. Adding this group changes residual allocations, even
though the older component requests are unchanged. Use a new manifest/output when
changing campaign versions; existing archives are not relabelled as V10.

## Explicit new combinations

| Axis | Values |
| --- | --- |
| Source | Sampled polynomial; sampled dense network; sampled RF/ExtraTrees fitted on support-only, batch-reference or independent mixed populations |
| Shape | 32 rows / 8 context / 2 observed features; 128 rows / 32 context / 4 observed features |
| Fixed regime strata | MCAR, four-row block masking, MAR, self-driven MNAR |
| Sampled regime stratum | MCAR/block/MAR/self-MNAR with probabilities 0.4/0.2/0.2/0.2 |
| Hidden simulator driver | One extra latent-MNAR stratum for each forest lifecycle and shape |
| Targets | Regression with sampled Gaussian observation noise |

Five source families × two shapes × five ordinary regime strata give 50 cells.
The three forest families × two shapes add six hidden-driver cells. This is a
bounded authored interaction grid, not a claim to cover every Cartesian product.

Every ordinary stratum samples severity per task, even when its regime is fixed.
MCAR/block probability is uniform on [0.05, 0.4]. MAR's driver coefficient and the
MNAR slopes are uniform on [0.2, 2]; logistic intercept is -1.5. The same realized
severity also sets target-noise standard deviation. This deliberate coupling is
an r0 experiment with explicit units, not a fitted real-world relationship.
MAR masks all but the final observed column, retaining that column as its driver.
All other regimes mask every observed column. There is no hidden repair or redraw.

The dense source uses existing per-task network construction. Forest sources
sample RF/ExtraTrees family, estimator count 2–5, bootstrap fraction [0.25, 1], and
feature-count/fraction/square-root/all choices. Their fit-depth setting is three.
Support fits use actual context rows; batch references use all episode rows;
independent fits use a separate 32-row Gaussian table. These lifecycles remain
separate labels and retain complete fitting custody.

Each forest skeleton has one additional root coordinate that is **not** returned
as a learner feature. Its fitted equation can use that coordinate. Hidden-driver
cells select that root coordinate for the masking policy; the retained driver
provenance binds it to the original source rows. Simulator replay now dispatches
both fixed and sampled population-fit graphs through their existing lifecycle-aware
functional replay. It does not refit a backend, including for support-only splits.

## Replay, measured coverage and limitations

Each generated archive retains the sampled policy index, parameter draw receipt,
realized request, missingness data and source-bound fitting/network provenance.
Restoring the unobserved source must recover exactly the clean inputs, targets and
source recipe. Observation sampling does not change the mechanism draw stream.
The same plan and output can be resumed through `run_coverage_shard`; do not change
seeds, policies or output identity during resume.

For a fixed-regime cell, its quota identifies the requested regime. The
`sampled-mix` tag only identifies the selector: inspect `selected_index` and its
retained prior to count realized modes. A positive masking probability does not
guarantee a nonempty mask in a finite table. Likewise, allocation floors do not
establish useful functional diversity or downstream benefit.

Focused checks cover every new cell at two IDs, exact clean-source restoration,
policy/severity custody, latent-channel exclusion from observed features, and
per-task source variation. Guarded archive/resume checks cover all five source
families. Additional checks disable fitting during driver extraction/replay for
both fixed and sampled plans across all three population lifecycles. The retained
numerical census uses direct generation/archive APIs for the 56 new cells; it is
not a guarded throughput measurement of the entire 1,432-cell campaign.

Classification observation combinations, probability-forest allocations, arbitrary
stage order, broader conditional laws and all remaining source mixtures still need
separate coverage work. These items remain generator work in #28–30. This profile
does not move them to UI issue #126. The Colab campaign notebook now pins this implementation and exposes V10,
including a separate 56-cell demonstration. Full V10 and hosted/GPU
qualification, representative larger-size resource measurements and 100M execution
remain pending.
