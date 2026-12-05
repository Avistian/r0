# Dataset capacity of the current generator

The generator is not limited to 48 datasets or presets. Those are editable starting
assemblies; each task samples dimensions/mechanisms according to its declared laws.
**100 million requests are addressable in one run. We have not demonstrated 100
million distinct, useful datasets, nor production throughput at that scale.**

For the number of broad configurations rather than generation speed, see the
[dataset breadth estimate](2026-12-05-dataset-breadth-estimate.md). It derives
mechanism/view and graph counts separately and explains why useful diversity
remains unmeasured.

## What the counts mean

| Quantity | Current evidence |
| --- | --- |
| Requested tasks per run | 1–100,000,000 (`RunRequest`) |
| Task addresses per seed | Nonnegative integers below 2^63; request interval must fit |
| Flat mixture components | Up to 256; all 48 starting assemblies × 3 task types fit |
| Fresh local capacity probe | 180/180 saved; 180 distinct input/target buffer hashes |
| Broader functional audit | 212/226 saved; 14 explicit resource refusals, including 2 deliberate one-byte limits |
| Unique useful prediction problems | UNKNOWN; buffer uniqueness is not semantic diversity or learning benefit |

These are different denominators. Do not multiply 48 by the seed space and call
that the number of useful datasets. Finite precision, shared mechanisms, frozen
sources and equivalent tasks can all produce redundancy. Run admission and
mixture freshness checks are not certificates of useful diversity.

## Measured small-table workload

A new local probe generated three batches of 20 tasks per family, all regression,
64 total rows, eight features and 32 context rows. One generation worker and one
numerical thread, seed 20261205, task starts 1000/1020/1040. Each batch allowed
120 seconds and 64 MiB saved output. All completed without refusals or retries.

Generation plus archive/receipt writes are timed; imports, subsequent archive
reads, graph rendering and training are excluded. Bytes include run metadata,
receipts and archives. Distinct table hashes cover complete input and target buffers.
The host is local Linux/WSL2 arm64, not a reserved production machine. No paid work,
cloud calls or real-data downloads were used.

| Family | Saved | Seconds total | Datasets/s | Range across batches | Bytes/dataset |
| --- | ---: | ---: | ---: | ---: | ---: |
| Analytic linear | 60 | 1.77 | 33.86 | 31.27–37.73 | 8,069 |
| Linear causal graph | 60 | 91.91 | 0.653 | 0.505–0.799 | 291,714 |
| Dense network | 60 | 4.46 | 13.45 | 12.33–14.75 | 20,358 |

The observed ranges are not confidence intervals. Especially for the fast families,
these are short timing windows. The earlier ten-task probe had different rates;
batch amortization, task addresses and host activity matter. A sustained benchmark
with a fixed production mixture is still necessary.

Reproduce using `python3 scripts/run_check.py python scripts/probe_family_capacity.py
outputs/capacity-new` from the repository root with its existing environment. The
output directory must be new. Published [batch results and hashes](generator-validation/capacity-probe.json)
retain every measured batch. This reruns generation, not merely a cost formula.
The retained script hash identifies the [exact executed source](generator-validation/capacity-executed.py.txt).
The committed runner only wraps the scope-description string for formatting;
its parsed Python AST is identical to that executed source.

## Conditional time and storage estimates

The following are **arithmetic scenarios at the above small-batch rates**, assuming
unchanged workload, rate, success and storage behavior. They are not observed daily
production or promises. TB means 10^12 bytes. No parallel scaling is assumed.

| Workload, one worker | Datasets/day scenario | Days for 100M | Stored output for 100M |
| --- | ---: | ---: | ---: |
| Analytic linear only | 2.93M | 34 | 0.81 TB |
| Linear causal graph only | 56,400 | 1,773 (~4.9 years) | 29.17 TB |
| Dense network only | 1.16M | 86 | 2.04 TB |
| Equal task counts across these three | 158,000 | 631 (~1.7 years) | 10.67 TB |

The equal-three case is an illustrative calculation, not an accepted training
mixture and not a run of all 48 assemblies. It uses total time per saved task:
`mixture_rate = 3 / (1 / linear_rate + 1 / graph_rate + 1 / network_rate)`.
Averaging the three rates directly would overestimate production.

For time T, storage B, saved-task rate r and bytes/task s, an approximate output
count is `min(T*r, B/s)`. At the API defaults of 120 seconds and 256 MiB, these
measurements imply roughly 4,100 linear, 78 graph or 1,600 dense tasks **if count is
increased and all other assumptions hold**. This is not a forecast of Explorer
button behavior: Explorer requests one task and ordinarily uses a 60-second run
budget. The coordinator deadline is checked between tasks, not a hard kill timer;
use the guarded runner for hard process deadlines.

One decimal TB would hold approximately 124M linear, 3.43M graph or 49.1M dense
outputs at the measured sizes, before free-space reserves, filesystem metadata,
backups and any changed grouping. These are apparent file bytes, not allocated
filesystem blocks. The probe uses one archive per task: blindly scaling that layout
would create 100M archives plus receipts/directories. Streaming or tested larger
groups/shards are needed for a practical production storage design.
Stored graph parameters/receipts can dominate
small-table size. Streaming avoids retaining the full corpus, but still requires
sufficient generation rate, buffers, replay metadata and training checkpoints.

Larger tables invalidate these timings. For illustration, 100M tables with 1,024
rows × 100 features require 40.96 TB of float32 feature values alone (81.92 TB at
float64), before labels, masks, generator metadata or compression. These are byte
calculations, not measured large-table archive sizes.

## What prevents a trustworthy 100M plan

- Full I2 and network hyperprior draws were not admitted in the three-address census.
  Some other graph draws exceeded working-memory or raw-record budgets. Larger
  explicit budgets or separately named bounded priors need their own measurements;
  silently clipping/dropping/redrawing changes the training distribution.
- There is no measured sustained rate for a frozen broad mixture, larger tables,
  multiple workers, concurrent training, restarts or long-lived storage. The library
  accepts up to 16 workers; linear speedup has not been measured.
- Semantic coverage, duplication, rare-regime frequency, class support and learning
  benefit need predeclared audits and controlled learning comparisons. The 180
  distinct buffers do not establish that all 180 tasks teach different lessons.
- Learner/training and comparison prerequisites in #36/#37 are still separate gates.

The useful next scale test is a bounded, frozen candidate mixture with representative
sizes, explicit resource envelopes, measured failures and generation/training
contention. Use its saved-task rate and bytes/task for budgeting. This note does not
authorize or launch that larger experiment.
