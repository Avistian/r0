# Binary balance after the 4k stage

## What the original A100 workers delivered

In #426 the typed generator fills 2,950 binary slots per 10,000
tables. Of those, 1,680 need the less frequent class to occupy roughly
1–20% of the labeled fitting prefix. The denominator here is **typed
binary tables**, rather than all tables or all labels. A minority quota
applied to a table says nothing about which of its two classes is rarer.

| [Live interval](measured-balance.csv) | Tables | Binary, all sources | Typed binary | Below minimum | In range | Share in range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4k | 12,000 | 4,001 | 3,540 | 0 | 2,016 | 56.95% |
| 25k | 2,400 | 846 | 756 | 17 | 230 | 30.42% |
| 60k | 1,200 | 423 | 378 | 8 | 113 | 29.89% |

The long-stage sampler preserved the number of binary tasks. It
assigned no minority quota. On the [earlier CPU sample](measured-balance.csv)
of 7,200 B tables, 697 of 2,268 typed binary tasks landed in the range
(30.73%). This difference is large enough to track explicitly even
though the long stages contribute only 1.89% of the 50M tables.
It is separate from the [class-balance parity check](parity-checks.md),
which compares implementations on the same random inputs.

## Preserve the shapes and specify the desired minority counts

I added an optional policy called `graph-supply-long-balance-v1`
in [the long-stage sampler](../../../scripts/graph_supply/variable_pool.py).
The natural version is the historical comparison. Both B and C exclude
Equal-weight and allocate 63 of every 200 positions to typed binary
tasks. Each position gets a fresh graph. There is no sibling reuse in
these two stages.

Use the absolute 200-table block number to initialize a running index
of typed binary slots at 63 times the block number. Within the block,
advance it once for every typed binary position. Assign a minority
constraint whenever rounding that index times 168/295 to the nearest
integer increases the total. Count remaining typed binary slots in a
separate stratum above the same upper threshold. This preserves prefix
counts across boundaries and retries. The phase at the start of B is
only a deterministic starting offset. Stage A retains its existing
59 typed binary slots per 200 positions.

For a fitting prefix of `n = min(4096, labeled rows)`, the minority
must occur between `max(2, ceil(32 n / 3072))` and
`floor(612 n / 3072)` times, inclusive. For 4,096 labeled observations
the range is 43–816. A 42 is a refusal for either typed binary stratum.
An 817 may qualify for the ordinary stratum. These checks use no query
labels. Every rejection keeps its reason and costs time. Each new
address must pass all checks, including OOB.

| [Planned inventory](typed-quotas.csv) | Total | All binary | Typed binary | Minority quota | Other typed binary | Largest prefix difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B | 822,400 | 289,896 | 259,056 | 147,530 | 111,526 | 0.706 table |
| C | 120,400 | 42,441 | 37,926 | 21,599 | 16,327 | 0.509 table |

The last column rounds up. The [independent count](quota_check.py)
uses rational arithmetic across all 942,800 later positions and checks
the original class, source, table count and order. The CPU runner keeps
the original shape hash and adds a second hash over the shape, policy
version and ordered roles. The [observed-count check](balance.py)
verifies the prefix, both selection tags, the planned total and the
identity of the matching CPU window. It also checks the SHA-256 of
each input A100 record before counting its accepted tasks.

An initial smoke test generated the first eight typed binary positions
of each stage. The first eight B positions took 47 proposals. The first
eight C positions took 55, including one overflow grant. All 16 matched
their requested strata. These selected positions give no throughput
estimate. No extra missing-value or shortcut screen was introduced in
the long stages by this policy.

## The three aligned blocks before correction

An [independent census](long-balance.csv) over the initial, heavy and
last blocks confirms that the imbalance was consistent across the CPU
checks and the earlier A100 runs. The denominator for the percentage is
the typed binary count. Categorical and wide counts both refer to the
entire stage sample. Wide means at least 128 features.

| Stage | Tables | Typed binary | Too few | In range | Too many | In range share | Categorical | Wide |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B | 16,000 | 5,040 | 134 | 1,553 | 3,353 | 30.81% | 11,189 | 629 |
| C | 8,800 | 2,772 | 76 | 838 | 1,858 | 30.23% | 6,179 | 290 |

The in-range percentages were about 26 points below the 56.95% target.
The earlier timings consequently cannot establish the compute cost of
filling the requested minority slots. This is a selection problem within
a source. It can coexist with correct overall binary and source totals.

## The corrected six blocks

The [proposal ledger summary](matched-service.csv) counts 24,800
admitted tables and [64,436 refusals](matched-reasons.csv). The minority
rule held for every typed binary position. It changes what a worker must
produce. A price based on the original samples would miss the extra work.

| Stage | Admitted | Refused | Typed binary | Required minority range | In-range share | Worker time spent on refusals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B | 16,000 | 41,220 | 5,040 | 2,870 | 56.94% | 67.13% |
| C | 8,800 | 23,216 | 2,772 | 1,579 | 56.96% | 56.72% |

The [B initial](balanced-b-initial-cpu-supply.csv) and
[B tail](balanced-b-tail-cpu-supply.csv) blocks retain complete CPU
delivery receipts. A local memory incident interrupted the other four
streams. For those, [the restart record](recovered-inputs.csv) binds each
compressed input, its completed slots and its reconstructed proposal
ledger. It preserves 12,398 admitted slots and remeasures 3,602 missing
slots in full. Four attempt records belonged to unfinished slots and were
superseded by the new measurements. Their count remains in the restart
record. A partial trailing line cannot count as a record.

The three original producers and ten recovery workers shared their host
with other work. Their wall times include this contention. The recovered
records measure proposal service only. They provide no uninterrupted
rate, group digest or live learning interval. The local service data
include all 89,236 audited attempts. Every available admission fit used
at most 4,096 labeled rows and routing used at most 2,048. The
[estimated host sizes](decision.md) are sensitive to these timings.
