# Preparing the 91 / 7 / 2 run

**Paid submission is locked.** The three inventories use the same recipe,
model pair and 512-feature limit. Nobody has chosen a total or trained any
of the main tables. Preparing and auditing a packet are local operations.

[Operator checks](runbook.md) · [CPU supply check](supply.md) · [Width sensitivity](widths.md) ·
[Course](course.md) · [Review and fixes](review.md) · [Rising results](../rehearsal/rising/results.md) ·
[Why reviews moved](../rehearsal/rising/offline.md)

## Which plan has room for a setback?

I would qualify **40M** first. Its estimated cost is above the $900
preference. Its planned reservations leave $58.94 below the $1,250
training ceiling. The 45M and 50M central estimates also fit, but the
guard counts the maximum of every call and leaves them blocked at the
current speeds. A future guarded pilot must measure both learner and
producer at the same time before prices can be revised.

| Training tables | A | B | C | Calls | Base USD | 15% slower USD | Sum of maximums USD |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [40M](plan-40.json) | 36,400,000 | 2,800,000 | 800,000 | 60 | 987.09 | 1,129.54 | 1,191.06 |
| [45M](plan-45.json) | 40,950,000 | 3,150,000 | 900,000 | 68 | 1,111.95 | 1,272.47 | 1,342.13 |
| [50M](plan-50.json) | 45,500,000 | 3,500,000 | 1,000,000 | 74 | 1,236.19 | 1,414.67 | 1,490.32 |

On one A100 the base worker times are **161.5, 181.9 and 202.3 hours**.
The [calendar exercise](course.md#how-much-calendar-time-does-that-buy)
adds separate CPU reviews and lets the reader vary time between calls.

These are scenario estimates. No new provider charge, throughput result
or quality score follows from the schedule. The training ceiling applies
to the new campaign. The previous ten ledgers remain separately sealed
at $608.98769380 of historical maximums. The same main ledger covers all
three possible choices. An interruption keeps the entire charge.

The [worker reconstruction](chains.py) matched every shape digest,
specialist count, microbatch count and scheduled FLOP count across
all 202 proposed calls. These are mutually exclusive alternatives.

| Inventory | Windows checked | Microbatches checked | Main training credit |
| ---: | ---: | ---: | ---: |
| 40M | 2,745 | 425,456 | 0 |
| 45M | 3,088 | 478,176 | 0 |
| 50M | 3,432 | 531,830 | 0 |

## How the stream changes

A 56,097,233-parameter pair uses separate classification and regression
specialists. Each table activates one. Neither 1M result measures this
pair at this schedule. The learner draws live synthetic problems. The
48 development datasets stay on the CPU review host. D16 and #25 stay
sealed throughout.

The main clock counts **tables**. A rejection, speculative candidate,
a prepared page, a qualification pass or a repeated execution of an
already credited prefix adds zero tables. The stream can take up to four
disjoint draws from a binary graph. Each admitted learner matrix has
its own SHA-256 entry, with signed zero normalized. The source census
reconciles independent graph fits, additional draws and Equal-weight
tables against this count. Distinct graph counts are knowable only after
generation.

Within A, 187 of every 200 slots are Graph SCM and 13 are Equal-weight.
B and C are graph-only. That gives 94.085% graph and 5.915% Equal-weight
across the whole run. The same 51-cell policy and support screen apply to
all three totals. There is no replacement family on refusal. Each
200-slot block in B and C contains 135 classification and 65 regression
slots.

| Stage | Row cap | Target mean rows | Target mean features | Realized 40M shape-plan means | Peak LR |
| --- | ---: | --- | --- | --- | ---: |
| A | 4,096 | 512 → 1,024 | 24 → 30 | 602.59 × 25.00 | 0.0008 |
| B | 25,000 | 1,024 → 3,072 | 30 → 35 | 1,405.98 × 30.94 | 0.0001 |
| C | 60,000 | 3,072 → 15,750 | 35 → 44 | 5,297.71 × 36.93 | 0.00002 |

At each window midpoint, let `t` be the fraction of that stage's tables
consumed. Move each target by `0.1 t + 0.9 t⁶` of its stage increase.
At 50% the target has moved 6.4% of the way. At 75% it has moved 23.5%.
The next stage starts at the preceding endpoint. Its cap also expands.
A discrete exponential tilt adjusts each mean with the smallest KL change
to the original law. Drawing shapes for groups weights each proposal by
inverse batch capacity, so a large batch of small tables does not silently
dominate the table distribution. The early A batch ceiling is applied
after sampling. All slots keep their labels and shapes.

| Total | Equal-weight | Width ≥256 | Rows >25k | Rows >50k | Rows ≥25k and width ≥256 | Exactly 60k × 512 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40M | 2,366,000 | 267,570 | 33,192 | 5,365 | 1,343 | 200 |
| 45M | 2,661,750 | 302,465 | 38,571 | 6,259 | 1,539 | 200 |
| 50M | 2,957,500 | 335,034 | 42,804 | 7,177 | 1,745 | 200 |

Each schedule places 200 maximum-size training examples in 100 C windows
between 5% and 95% of the stage. They replace ordinary slots of the same
specialist inside the selected total. The independent boundary checks
cover 4,096, 25,000 and 60,000 rows at 512 features. Only five real
development datasets reach the C context cap and none reaches 256
predictors. These tests alone cannot establish generalization at 512.

## What changed after rehearsal

- Wide Equal-weight searches could block the end of an A window. Keep
  the first two pages, then open up to 16 wide searches early. Selection
  uses scheduled widths and roles only. This can hide search time behind
  other work. It cannot guarantee the input-wait gate.
- Each specialist advances its own learning-rate clock by the number of
  tables applied. It warms up for 1%, then follows a cosine to 1e-7.
  Same-stage resumes restore the optimizer and clocks. A stage transition
  transfers approved weights and starts fresh optimizers. The 64-table
  accumulation target allows complete microbatches and merges short tails.
- Early A regression still dampens rate spikes from unusually large norms.
  The loss uses support-standardized synthetic regression labels bounded
  to ±32. The journal keeps the raw tail diagnostic. Every evaluation
  uses the original labels. The frozen generator stays independent of
  query labels.
- Finite-weight checks after each update, loss and gradient alarms and
  the fixed 256-table synthetic panel remain inline. A snapshot of both
  specialists queues CPU development review. It never waits for a
  development score with a training GPU booked.
- The operator transfers only the new journal suffix and missing files.
  It verifies the complete active prefix, preserves rejected decisions
  and can recover a directory switch interrupted between renames.
  Three generations, the best reviewed snapshot and all pending reviews
  remain recoverable. A stage cannot advance on an unscored request.

## How the estimate works

For each scheduled batch count three times the paired model's forward
FLOPs for the active specialist. The [calibration table](../rehearsal/rising/periods.csv)
combines earlier variable-shape throughput for the larger model with
Rising's producer seconds per table, non-review overhead and observed
worker price uplift. Those jobs used different shapes and optimizers.
Divide ordinary model work by the A100's 312 TFLOP/s BF16 peak and the
observed compute fraction. Each window costs the longer of this time and
producer time. For exact 60k × 512, add the [measured full-shape interval](../graph-supply/gate-live.csv)
of 363.018848 / 30 seconds per table in place of that model.
Then add overhead. The slower case divides active time by 0.85 before
adding overhead. CPU review elapsed time remains outside GPU bookings.

The reservation calculation uses $0.00169196 per second for an A100,
64 CPU cores and 48 GiB host RAM. Each timeout includes the slower case,
overhead and a 300-second margin. Count 242 more seconds and $0.16 per
call. The pilot has an 800-second limit and a maximum of $1.92302232.
The regular timeout cap is 12,000 seconds. The price model assumes no
interruptions. It cannot account for new pricing or prove actual spend.

At 30% **compute** MFU with the old producer rates, estimates fall to
$895.04, $1,008.73 and $1,120.59. Compute MFU excludes input delay.
For 40M, A would need about 425 ordinary tables/s and B about 131/s
for 30% **learner** MFU. The older producer clocks imply about 124/s
and 47/s. These are different shape distributions. Measure the new
combination before interpreting a cheaper projection as attainable.
