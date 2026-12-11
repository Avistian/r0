# Official TabICLv2 and public typed-I2 comparison

The closest available public r0 typed-I2 path remains substantially slower on
successful draws and does not yet reproduce upstream's full acceptance pipeline.
The same-host comparison is now complete for the predefined 20 requests:

| Task | Official native outputs | Official median seconds | r0 outputs after relaxed admission | r0 successful-output median seconds |
| --- | ---: | ---: | ---: | ---: |
| Regression | 10 / 10 | 0.274915 | 8 / 10 | 15.526787 |
| Binary classification | 10 / 10 | 0.328546 | 7 / 10 | 13.214070 |

The r0 medians describe **selected successful outputs**, not overall throughput
or a law-equivalent speed ratio. All failed attempts remain in the evidence.
Two returned r0 classification datasets lack full context/query label coverage;
they are not silently removed from the timing cohort or called learning-ready.
Precision, RNG, generated mechanisms, pruning, and acceptance semantics still
differ as detailed below. This does not establish that the historical 190× gap
has closed. Sampling, custody checks, and retained JSON emission require another
optimization round before this path can compete on generation cost.

The official prior generated all 20 requested datasets successfully in a quiet
local CPU window on 2026-12-11. These are fresh reference measurements, not a
reproduction or closure of the historical 190× comparison.

| Task | Accepted / requested | Median seconds | Mean seconds | Range seconds | Active columns |
| --- | ---: | ---: | ---: | ---: | ---: |
| Regression | 10 / 10 | 0.274915 | 0.381923 | 0.098945–0.882093 | 55–64 |
| Binary classification | 10 / 10 | 0.328546 | 0.398062 | 0.119886–0.810432 | 55–64 |

[summary.json](summary.json) indexes the [regression record](regression.json) and
[classification record](classification.json), which retain every seed,
output-array hash, wall/CPU time, RSS, source identity, dependency provenance,
and configuration. No failed seed
was dropped. Both tasks used predefined seeds 173 through 182. Maximum observed
RSS was 484,003,840 bytes. Ten draws are descriptive evidence, not a significance
test, a GPU supply guarantee, or a full prior characterization.

## Exact source and timing boundary

The unmodified public `tabicl.prior.PriorDataset` came from the clean official
[5cbfd7911897f727e858bafab0ebc4eca513a97c commit](https://github.com/soda-inria/tabicl/tree/5cbfd7911897f727e858bafab0ebc4eca513a97c).
Its source identity and clean status were checked before and after each run.
The source checkout was `/tmp/r0-tabicl-official-5cbfd79`.

Settings: 1,024 rows, 64 requested columns, half context/half query, one dataset
per batch, one worker, one numerical thread, graph prior with 2–32 nodes, graph
overlap filter **on**, ExtraTrees dataset filter **on**, and native float32.
Upstream removes constant columns and pads to the requested width, so 64 padded
columns do not mean 64 active features. Its native categorical-feature law stays
enabled. Classification is fixed binary; regression has no class labels.

Measured wall time spans the complete public `get_batch()` call. It includes all
native retries, graph and dataset filtering, feature/split repair, and batch
assembly. Import and constructor setup, output hashes, and report writing are
excluded and reported separately. No dataset archive serialization was timed.
The corresponding r0 family benchmark times generation plus public validation;
its explicit array hashing and archive writing are separate fields. Public r0
emission itself may construct retained JSON, unlike official tensor-only output.

Each seed ran in a fresh subprocess with a 120-second whole-process timeout and
a 4 GiB RSS ceiling, polled through Linux `/proc` every 50 ms. Transient overshoot
is possible. CPU timing runs were sequential. Python socket auditing blocked
connections, bindings, and DNS lookup; Hugging Face offline flags were enabled.
This is not an OS network namespace. No models were loaded.

The existing r0 Python 3.12 environment supplied the numerical stack and
`xgboost-cpu==3.4.1`. Existing cached einops 0.8.2, psutil 7.2.2, and tokenizers
0.23.3 were exposed through an external-process `PYTHONPATH`. No packages were
installed, files copied into the environment, upstream edits made, or data/model
downloads performed. Cached payload hashes are in the summary. Actual imported
module paths are also retained in each raw report.

Raw report directories are `/tmp/r0-tabicl-fixed-regression-10-rss` and
`/tmp/r0-tabicl-fixed-classification-10-rss`. Each contains the exact executed
`benchmark_tabicl_reference.py`; its SHA-256 matches `driver_sha256` in the report.
The working harness subsequently gained optional diagnostics and r0 comparison
support, so its current hash can differ without changing these retained runs.
The original [executed driver](official-driver.py.txt) is retained here with the
same hash for review without access to the temporary directories. New runs
snapshot the driver and both helper modules beside their reports and record
each file hash.

## Closest supported r0 comparison

[r0_i2_comparison_request.py](../../../scripts/r0_i2_comparison_request.py) authors
an explicit `I2TypedBatchRequest` using public r0 APIs. A constructor check and
bounded 16-row, two-feature actual regression smoke succeeded. Full-size
comparative measurements used that public request, not the ready production
`graph/source-i2` preset.

Schema diagnostics are now complete for all 20 reference draws. Every traced
output hash exactly matched its uninstrumented reference. The
[regression diagnostics](schema-regression/metadata.json) and
[classification diagnostics](schema-classification/metadata.json) link individual
seed records and bind both source reports by hash. All original native binary
draws had both labels in context and query. Accepted proposals contained 6–64
categorical columns for regression and 0–64 for classification. The
[diagnostic harness](schema-harness/benchmark_tabicl_reference.py.txt),
[I2 helper](schema-harness/r0_i2_comparison_request.py.txt), and
[validator](schema-harness/tabicl_reference_validation.py.txt) are retained with
their recorded hashes. These diagnostics ran alongside unrelated checks; their
instrumented times are deliberately excluded from performance claims.

The authored r0 timer covers public `sample_i2_typed_batch` followed by
`generate_task`, including custody checks and retained recipe JSON emission.
It excludes output hashing and archive serialization. It does not include the
catalog runner's request matching or online source machinery; do not combine
its eventual timings with the separate catalog-generation speed table.

| Dimension | Official fixed reference | Closest authored public r0 request |
| --- | --- | --- |
| Requested shape | 1,024 × 64 | 1,024 × 64 |
| Context rows | 512 | 512 |
| Graph nodes | Native 2–32 | I2 proposal 2–32; no production 8-node cap |
| Graph predictability | Native overlap filter on | Public ancestor-overlap filter on |
| Actual population / fitting rows | Native graph receives all 1,024 rows | Typed actual-batch request with calibration rows = 1,024 |
| Parent mapping | Native concat/aggregate catalog | `ParentCompositionPrior(source="tabiclv2")` |
| Numerical converter | Native uncorrected setting | `historical-tuple`, activation warping off, Kumaraswamy on |
| Roots / functions / categorical modes | Native catalogs | Four root families, eight function families, seven categorical modes |
| Weights / categorical logits | Native implementation | Explicit source-weight batching and source-logits policies |
| Outer categorical schema | Sampled natively per proposal | Explicit cardinality list; no public native outer law |
| Dataset filter / split repair | Native ExtraTrees and postprocessing enabled | No public typed-I2 hook; do not pretend enabled |
| Precision | Native float32 | Native r0 float64 |
| RNG | Global NumPy/Python/Torch streams | Four independent `SeedSequence(seed).spawn(4)` streams |
| Retained evidence | Accepted tensors and benchmark receipt | Public recipe custody, retained draws/fits, TrainingTask validation |
| Limits | Timeout/RSS supervisor; native internal retries | Same supervisor plus finite graph/resource admission limits |

The helper defaults to continuous feature schema and allows explicit categorical
cardinalities. For a closer schema-conditioned comparison, an **independent
diagnostic** official run can use `--capture-schema`: Python return tracing records
all `sample_categorical_sizes` outputs from the pinned function without replacing
it. With batch size one, the final schema belongs to the final accepted proposal.
The harness requires `--schema-report` and `--schema-reference` together and
checks task, seeds, completed status, source revision, trace identity, settings,
shapes, finite outputs, and traced/untraced array-hash equality before generation.
It retains both report hashes and the matched output hashes. These cardinalities
describe the accepted **proposal**, not emitted feature order after categorical /
numerical concatenation, permutation, and constant-column removal. Trace timings
are never speed evidence. Matching an accepted schema does not make the generators,
rejection conditioning, or RNGs identical.

Generating r0 with the number of active columns from an official output would
change its requested graph problem. That is not equivalent to requesting 64 and
letting upstream prune constant columns. Keep the primary requested width fixed
and report both effective widths; any reduced-width sensitivity run is separate.

A separate official `--no-dataset-filter` component experiment can help isolate
the public r0 gap. It must not replace the filters-on reference, be described as
an optimization, or erase remaining split/postprocessing differences. The
`--protocol stage1` sensitivity uses native feature 1–100, class 2–10, and train
fraction 0.3–0.9 laws, but still uses batch size one rather than the released
training batch/group/worker configuration. Neither optional study is included
in the measured table above.

## Uniform admission sensitivity and complete outcomes

Both r0 cohorts used the same native accepted-proposal schemas, seeds 173–182,
requested 1,024 × 64 shape, 2–32-node law, typed converters, parent catalog,
calibration rows, validation, and 4 GiB RSS / 120-second process watchdog.
Only declared computational/storage admission bounds changed between cohorts;
no r0 runtime source was edited, semantic guard bypassed, or successful seed
selected for retry.

| Declared admission setting | Initial cohort | Relaxed cohort |
| --- | ---: | ---: |
| Parameters | 8,000,000 | 64,000,000 |
| Estimated working bytes | 4 GiB | 256 GiB |
| Raw numeric records | 8,000,000 | 64,000,000 |
| Raw working bytes | 2 GiB | 64 GiB |
| Observed process RSS ceiling | 4 GiB | 4 GiB |
| Whole-process timeout | 120 s | 120 s |

The large declared byte budgets permit admission estimates; they do not allocate
that memory. The actual RSS watchdog remains unchanged, with the documented
50 ms polling limitation. r0's admission estimates couple numeric record counts
to byte reserves and can reject a request at approximately 384 MiB observed RSS.
For example, typed-batch planning reserves `32 × rows × (latent widths + category
cardinalities)` extra records, while converted planning caps available raw bytes
at `32 × remaining parameter budget`. Relaxing only an estimated byte cap cannot
remove that coupled parameter restriction.

| Cohort / task | Tensor outputs | Admission errors | All-attempt generation seconds | All-attempt process seconds |
| --- | ---: | ---: | ---: | ---: |
| Initial regression | 0 / 10 | 10 | 42.196739 | 70.747824 |
| Initial classification | 0 / 10 | 10 | 31.451398 | 58.857000 |
| Relaxed regression | 8 / 10 | 2 | 210.983392 | 241.772167 |
| Relaxed classification | 7 / 10 | 3 | 137.885418 | 168.764204 |

No request timed out or exceeded the observed RSS ceiling. Relaxed regression
peaked at 1,267,113,984 bytes and returned 38–64 active columns; classification
peaked at 763,625,472 bytes and returned 50–64 active columns. All returned arrays
passed shape and finite checks. No censored time is omitted from these totals.
Runtime source content remained unchanged, with SHA-256
`84ec9ce77840a2f782bf647dfe8b4af2acded88ae805d3ccca26515ee3df8228`
and checkout HEAD `660ee482050ff9c4b8a10165b426ddd44b884e78`.

The [initial regression](r0-initial-regression/metadata.json),
[initial classification](r0-initial-classification/metadata.json),
[relaxed regression](r0-relaxed-regression/metadata.json), and
[relaxed classification](r0-relaxed-classification/metadata.json) metadata link
every seed record. Exact initial and relaxed driver/helper sources are retained
under `r0-initial-harness/` and `r0-relaxed-harness/`; their hashes are recorded in
the corresponding metadata.

In relaxed classification, seed 175 contains only class 0 in both splits. Seed
178 contains both labels overall but only class 0 in context. The other five
returned classification outputs contain both labels in both splits. These are
availability observations, not predictive-quality measurements. No public I2
hook supplied the upstream dataset filter or class-split repair.

The clearest next profiling target is regression seed 174: it took 44.276900 s
to sample and 27.341843 s more for public emission/custody, 71.618743 s total.
The official reference draw for the same requested shape/schema seed took
0.365951 s, but has different mechanisms, float32 precision, and native filtering.
Profile the r0 sampling and emission separately while preserving its array hash,
source task identity, full validation, schema, and resource protocol. Do not mix
profiling times into the uninstrumented table.

## Reproduction

Use the existing pinned checkout and a provisioned Python environment with the
declared upstream dependencies. The harness never installs or fetches them.

```bash
python scripts/benchmark_tabicl_reference.py \
  --checkout /path/to/clean/tabicl-5cbfd791 \
  --task regression --protocol fixed \
  --seeds 173 174 175 176 177 178 179 180 181 182 \
  --timeout 120 --rss-mib 4096 --out /tmp/official-regression
```

Repeat with `--task classification` and another output directory. Output
directories must not exist. Source mismatch fails before generation; missing
dependencies, errors, timeouts, and RSS limits remain explicit rows.

After schema diagnostics are verified, the corresponding r0 path is:

```bash
python scripts/benchmark_tabicl_reference.py \
  --checkout /path/to/clean/tabicl-5cbfd791 \
  --r0-checkout /path/to/r0 --task regression \
  --schema-report /path/to/verified-schema-diagnostic/report.json \
  --schema-reference /path/to/uninstrumented-reference/report.json \
  --seeds 173 174 175 176 177 178 179 180 181 182 \
  --timeout 120 --rss-mib 4096 --out /tmp/r0-typed-i2-regression
```

To reproduce the separate relaxed cohort, add
`--r0-parameters 64000000 --r0-working-mib 262144
--r0-raw-numbers 64000000 --r0-raw-working-mib 65536` and use a new output directory.

Do not calculate a success-only ratio when requests fail or time out. Preserve
the entire attempted cohort, elapsed budget, and censoring. No full-law r0 speed
ratio is claimed in this document.

For new diagnostic and r0 runs, receipts also retain distinct target count and
classification label coverage in context/query rows, alongside active width.
Missing class coverage is reported, not silently resampled away. `ACCEPTED`
means the requested tensor output passed shape/finite checks; it does not mean
learning quality was measured or that r0 applied upstream's unavailable public
filter/repair steps. Original uninstrumented native reports predate the class
coverage field; any coverage attached later must be identified as coming from
an independently hash-matched diagnostic, not silently rewritten timing evidence.
