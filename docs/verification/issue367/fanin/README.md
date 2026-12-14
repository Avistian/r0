# Issue 367 G3 – bounded incoming graph edges

Select `generation.production_family_components(profile="bounded-fanin-v1")` to apply `geometry-graph-bounded-fanin-v1` to the ordinary Cauchy, attachment and motif entries. This profile changes the graph distribution. Other catalog entries keep their existing controls and limits.

The incoming edge rule runs after the original topology, observation layout and node widths have been sampled and validated. It runs before sampling functions or reserving receiving matrices. Each receiver keeps the longest suffix of its declared parent list that satisfies both limits.

- At most two parents, retaining pairwise combinations.
- At most 512 total incoming channels, matching the target feature width. Parent channels stay together.

The suffix preserves the last declared dependency and its order without drawing a tie-break seed. If the last parent itself exceeds 512 channels, generation refuses that sample. No incoming edge is replaced, and a non-root never becomes a root. Original node widths, observation assignments and all sampled edges remain in the recipe. A pruned draw can change reachability and downstream function parameters. The existing disconnected-target diagnostic uses the effective graph.

## Verification

The [public CPU tests](../../../../tests/generation/test_bounded_fanin.py) exercise `graph/lin` at 64 rows × 8 features.

| Seed | Sampled parent lists for receivers 3 and 4 | Effective parent lists |
| ---: | --- | --- |
| 173 | [0, 1, 2] and [0, 2, 3] | [1, 2] and [2, 3] |
| 175 | [2] and [2, 3] | [2] and [2, 3] |

Inspect `recipe.topology.parents` for the raw proposal, `recipe.graph.request.parents` for the effective graph and `mechanism.fan_in` for the rule. Replay checks both graphs. Seed 175 reaches the same final stream snapshots and emits identical inputs, latent scores and targets as the original profile. Changing the retained effective graph to the raw proposal invalidates the seed 173 replay.

The tests cover exactly 512 incoming channels, dropping a parent at 514, refusing a single 513-channel parent without advancing the caller's streams, and rejecting use on fixed edges or an already selected I2 proposal. This focused check does not establish wide-table admissions, throughput or downstream predictive quality.

## Cumulative six-size admission run

This CPU run combines #400 width support, G1 calibrated graph admission and G2 row chunks plus G4 float32 feature storage and G3 bounded fan-in.
The table counts successful generations out of 48 families per column. A timeout counts as neither a success nor an explicit refusal. The linked CSVs include timings, peak process RSS and refusal text.

| Rows × features | Default | Production | Production groups | Production refusals | Other production outcomes |
| --- | ---: | ---: | ---: | ---: | ---: |
| [4,096 × 256](results/4096x256.csv) | 19 | 36 | 5 | 12 | 0 |
| [4,096 × 512](results/4096x512.csv) | 11 | 32 | 5 | 15 | 1 |
| [10,240 × 512](results/10240x512.csv) | 8 | 29 | 5 | 18 | 1 |
| [25,000 × 512](results/25000x512.csv) | 6 | 25 | 5 | 21 | 2 |
| [60,000 × 256](results/60000x256.csv) | 14 | 24 | 5 | 23 | 1 |
| [60,000 × 512](results/60000x512.csv) | 7 | 20 | 4 | 27 | 1 |

At 25,000 × 512 the production profile admitted 6 analytic, 3 causal, 3 graph, 9 network, 4 tree families. This meets the D8 floor for this seed.

Other outcomes across both limits and all sizes include analytic/composition (6 × TIMEOUT), graph/gp (3 × TIMEOUT). No earlier successes were substituted.

The [worker records](results/raw) produced the [summary](results/summary.csv) and [checksums](results/SHA256SUMS). Rebuilding the report from retained records reproduced all files byte for byte. Timing on a shared CPU host is sensitive to contention. GPU performance remains unmeasured.

To repeat, use the combined changes above and the generator-width measurement and report scripts with two workers, seed 173, hashes only, a 4 GiB RSS guard and 120 seconds per case. Set `wide_linear` above 256 columns and `row_chunked` for all cases. Set `float32` for all cases. On production cases only, set `production_profile` to bounded-fanin-v1. Use these same case definitions during reconciliation.
