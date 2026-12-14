# #367 G2 · evaluating synthetic rows in blocks

Use `LinearRecipe(version="linear-row-chunked-v1")` as the task controls
for supported dataset families. The recipe and source IDs record this
choice. Existing versions keep their original evaluation paths.

## Scale check

Each row requested 512 columns at production limits, seed 173, with
half the table assigned to context. All 12 chunked tasks were training
eligible and returned exactly the requested shape. All nine comparisons
that produced arrays on both paths matched across inputs, scores, targets
and split-index hashes. At 60,000 rows the earlier network path refused
all three networks on estimated functional graph workspace. A refusal
has no completed table to compare.

[25,000-row worker receipts](25000x512.json) and
[60,000-row worker receipts](60000x512.json) preserve the second local
CPU run. The first run yielded the same array hashes. The control is the
#367 generator width census using the production task
version `linear-production-v2`. Process RSS includes the interpreter,
imports and output hashing. The final column times just generation and
validation. One seed on a shared host gives no sustained throughput claim.

| Family | Rows | Control peak MiB | Chunked peak MiB | Chunked seconds |
| --- | ---: | ---: | ---: | ---: |
| analytic/linear | 25,000 | 589 | 584 | 0.73 |
| analytic/linear | 60,000 | 862 | 860 | 2.05 |
| analytic/polynomial | 25,000 | 786 | 596 | 1.16 |
| analytic/polynomial | 60,000 | 1341 | 869 | 2.33 |
| causal/forward | 25,000 | 757 | 599 | 2.19 |
| causal/forward | 60,000 | 1140 | 874 | 4.44 |
| network/dense | 25,000 | 1964 | 605 | 0.93 |
| network/dense | 60,000 | refused | 911 | 1.53 |
| network/gated | 25,000 | 1966 | 613 | 1.68 |
| network/gated | 60,000 | refused | 920 | 2.77 |
| network/hyperprior | 25,000 | 1966 | 610 | 2.02 |
| network/hyperprior | 60,000 | refused | 930 | 3.34 |

## Evaluation and replay

- [Row blocks](../../../../src/r0/modules/priors/lib/row_chunks.py)
  use 1,024 rows with an unpadded final block. Smooth, Fourier and
  composite scores retain their existing 256-row projection blocks.
  The analytic input law, independent calibration and frozen weights
  are shared across all rows. Full inputs and scores remain resident.
- The linear seed and analytic recipe sampler retain the matching
  seed namespace. Through 256 features this is `linear-v1` up to 20,000
  rows and `linear-production-v1` above that. Wider tasks use
  `linear-production-v2`. The chunk index never seeds a new draw.
- Gaussian affine and activated causal graphs carry each node's
  innovation streams across block boundaries. Decoding still charges
  the original conservative full-table admission budget. Unsupported
  exogenous laws, pipelines and custom activation diagnostics refuse.
- [Standalone networks](../../../../src/r0/modules/priors/lib/chunked_network.py)
  stream a Gaussian root in row order. Their input node is identity,
  their structural noise is zero and their sampled weights and masks
  stay fixed. Admission charges the larger of the frozen network and
  runtime block estimates, plus the retained table, target workspace
  and indices. The old full-runtime guard remains in effect for callers
  requesting the full DAG. Other root laws refuse on this path.
- Activation diagnostics combine integer boundary counts across blocks
  before applying the 95% threshold. Labels, class probabilities,
  target noise and context splits are computed once for the full task.
  Floating-point matrix products may differ in the last bits across
  block sizes. The [public replay tests](../../../../tests/generation/test_row_chunked.py)
  check scores against original evaluation, exact repeated generation,
  uneven tails, calibration and diagnostics, and original row inspection.

The benchmark flag selects the chunked task for analytic families other
than exact GP, plus causal and network entries. Graph and tree families
keep their own resource policies. Exact GP retains its joint draw and
1,024-row limit. This change does not enable chunked fitting or GPU
training. GPU throughput and memory remain **NOT MEASURED**.

## Repeat locally

With the existing Python environment, run from the repository root

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/src"
out=$(mktemp -d)
python scripts/bench_family_speed.py \
  --families analytic/linear,analytic/polynomial,causal/forward,network/dense,network/gated,network/hyperprior \
  --sizes 25000x512,60000x512 --seeds 1 --limits production \
  --row-chunked --hash-only --out "$out/rows.json"
```

Group `cases` by row count to compare to the retained worker receipts.
Wall time and process high-water marks vary by host and contention.

## Cumulative six-size admission run

This CPU run combines #400 width support, G1 calibrated graph admission and G2 row chunks.
The table counts successful generations out of 48 families per column. A timeout counts as neither a success nor an explicit refusal. The linked CSVs include timings, peak process RSS and refusal text.

| Rows × features | Default | Production | Production groups | Production refusals | Other production outcomes |
| --- | ---: | ---: | ---: | ---: | ---: |
| [4,096 × 256](results/4096x256.csv) | 19 | 36 | 5 | 12 | 0 |
| [4,096 × 512](results/4096x512.csv) | 11 | 32 | 5 | 15 | 1 |
| [10,240 × 512](results/10240x512.csv) | 8 | 28 | 5 | 19 | 1 |
| [25,000 × 512](results/25000x512.csv) | 6 | 25 | 5 | 21 | 2 |
| [60,000 × 256](results/60000x256.csv) | 7 | 24 | 5 | 23 | 1 |
| [60,000 × 512](results/60000x512.csv) | 7 | 20 | 4 | 27 | 1 |

At 25,000 × 512 the production profile admitted 6 analytic, 3 causal, 3 graph, 9 network, 4 tree families. This meets the D8 floor for this seed.

Other outcomes across both limits and all sizes include analytic/composition (6 × TIMEOUT), graph/gp (3 × TIMEOUT). No earlier successes were substituted.

The [worker records](results/raw) produced the [summary](results/summary.csv) and [checksums](results/SHA256SUMS). Rebuilding the report from retained records reproduced all files byte for byte. Timing on a shared CPU host is sensitive to contention. GPU performance remains unmeasured.

To repeat, use the combined changes above and the generator-width measurement and report scripts with two workers, seed 173, hashes only, a 4 GiB RSS guard and 120 seconds per case. Set `wide_linear` above 256 columns and `row_chunked` for all cases. On production cases only, set `production_profile` to calibrated-graph-v1. Use these same case definitions during reconciliation.
