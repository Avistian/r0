# Lesson · From a million tables to a main-run decision

**Learning goal.** Separate the quantity and diversity of examples,
the work the model does, the rate at which examples arrive, and the
money that must be set aside. Each has a different unit. A training
plan can succeed on one and fail on another.

## Open the interactive lesson

Use the repository's verification environment. From the repository root,
choose an unused output path and run the [lesson builder](course.py).

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/scripts/mixture366:$PWD/scripts/mixture367"
python docs/verification/pretrain/course.py --out MainLaunch.html
```

Open the file in a browser. It works offline and contains aggregate
measurements and schedule summaries only. Switching from 40M to 50M
changes the example on screen. It has no effect on a run, a budget or a
launch decision.

Use these exercises with the [operator guide](runbook.md). The [two
rehearsals](../rehearsal/README.md) supply the historical evidence.

## Exercise 1 · What is a table?

For a given synthetic graph, make four independent row draws without
overlap. There is one sampled function and four learning problems. The
learner consumes only accepted, prepared tables. The stream records
every failed search and stops on exhaustion. An alternative generator
would change the prior and the interpretation of the results.

On the [real CPU input check](supply.md), try reconciling 13,600 feature
matrices. There were 11,179 Graph SCM fits, 1,771 additional draws and
650 Equal-weight tables. 30,381 proposals were refused. No optimizer
update ran. Counting the first group alone understates input diversity.
Counting refusals as completed work inflates it.

During training, compare the number consumed with the number already
applied by both optimizers. The second can temporarily trail the first
during gradient accumulation. A committed cursor is the restart point.
Logs can show newer work that a crash would require us to repeat.

## Exercise 2 · Where does the budget go?

Choose 40M and select stage C. Two percent of all tables consume about
37.7% of the scheduled model work and 18.0% of the base cost. At long
contexts the model has more useful work per input, and prior measurements
show higher compute utilization. A table count alone cannot price this.

Move the clock to 50%, 75% and 100%. The mean target in C is approximately
3,884 rows at halfway and reaches 15,750 at the end. Rare inputs can still
reach 60,000 × 512. Exactly 200 examples at that boundary are deliberately
spread through C before the final 5%. An exponential tilt moves the
ordinary mean. Inverse-capacity weighting corrects how many tables each
draw puts in a batch.

The blue-green curve tracks the fraction of the increase in both means.
The dashed line is the scheduled Muon learning rate as a share of its
stage peak. Applied table count advances a separate clock for each head.
Study the timing. A slow rise in size spends fewer dollars early, but
more of the long examples arrive at a lower rate. Whether it sacrifices
long-context quality needs a controlled experiment. Compare the same
inputs and learning-rate clocks with only the order changed.

Next, switch to 45M and 50M. At 50M the base estimate is $1,236.19.
Booking every call at its maximum would require $1,490.32. The difference
matters because a failed attempt keeps its full reservation. Changes to
the [feature cap](widths.md) alone cannot bridge that gap.

### How much calendar time does that buy?

Use the **Extra time per call** slider to model queueing, transfer and
approval delays. The worker columns include modeled overhead on a single
A100 with 64 cores. The calendar columns include CPU scoring and an
illustrative five extra minutes per call. They assume no retries and
exclude the final evidence replay.

| Tables | A hours | B hours | C hours | Worker hours | 15% slower hours | CPU hours | Base days | Slower days |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40M | 103.21 | 29.17 | 29.12 | 161.51 | 184.82 | 7.82 | 7.26 | 8.23 |
| 45M | 116.05 | 32.68 | 33.21 | 181.94 | 208.20 | 7.90 | 8.15 | 9.24 |
| 50M | 129.14 | 36.31 | 36.81 | 202.27 | 231.47 | 7.99 | 9.02 | 10.23 |

To reproduce the calendar estimates, add the following four components.

1. Divide the sum of active and overhead seconds by 3,600. When
   throughput drops by 15%, divide only active seconds by 0.85 first.
2. Read the [ten Rising review durations](review-durations.json).
   These are the evaluator's recorded seconds for each development
   event, including the cost of the original entry calculations even
   when cached. Multiply the two full-scope timings for each stage by
   the large-to-medium duration ratio from the [18 matched CPU
   forwards](../rehearsal/rising/review-time.jsonl). That gives 0.26,
   0.83 and 6.06 hours respectively for the three pairs of reviews.
3. Use the median of Rising's four fast durations scaled by the 4k
   ratio, about 32 seconds per check. Count one entry check plus one
   per 5,000 combined updates in each stage. The number of updates
   depends on arrival order. The upper bound used here is the smaller
   of the microbatch count and the table count divided by 64, rounded
   down. Each specialist has at least 64 tables per window across all
   three inventories. The last small group joins the preceding update.
   This gives at most 75, 84 or 94 fast checks. A busier review host
   can still take substantially longer per check.
4. Add the chosen minutes times the number of calls. Changing from
   five to thirty minutes per call adds 25 hours for the 40M plan
   without increasing the modeled GPU bill. Divide total hours by 24.

These are scenarios for a planning conversation. CPU scoring can be
the longest delay between calls. It holds no A100 reservation. Keep
time available for interruptions, troubleshooting and local replay.

## Exercise 3 · Why can a full GPU still be slow?

A large microbatch can fill the device yet leave it waiting between
batches. A small input can require a lot of CPU work for rejection,
screening and preparation. The [54-second stall](../rehearsal/rising/stall.md)
illustrates this on Rising. Opening expensive, scheduled Equal-weight
searches early gives the remaining groups time to overlap that work.
The policy changes order, keeps the sample and makes no live speed claim.

At 40M, switch between the 30% and 50% learner targets. The model needs
roughly 425 and 708 A tables per second respectively. The earlier CPU
clock implies around 124 per second on that different mix of shapes.
An on-device benchmark alone cannot demonstrate that a producer will
supply this much work.

Let `F` be scheduled FLOPs, `P` peak FLOPs per second, `M` synchronized
model seconds and `W` exposed wait including transfers. Then

```text
compute MFU     = F / (P × M)
learner MFU     = F / (P × (M + W))
input wait      = W / (M + W)
segment MFU     = F / (P × elapsed segment seconds)
```

For example, one model second and 0.25 wait seconds imply 20% wait.
Spending another nine seconds on a checkpoint would yield a misleading
2.44% using elapsed time. The gate still sees 20%. The learner must pass
both MFU checks and the wait limit. Peak allocated GiB measures a separate
resource. The live band is 65–72 GiB with a hard upper limit at 72.

## Exercise 4 · Why did Skill change without an update?

Switch between the fast and full slices. The [two CPU scores](offline-rising.json)
come from **the same saved final Rising weights**, combined stage C step
354. A clean replay matched the stored 4k panel loss, the previously
saved diagnostics and both AUCs within 0.000001. The fast panel samples
three datasets per task and caps context at 2,048. The full A review
uses all 48 development datasets with up to 4,096 context labels.

| CPU replay | Skill | Binary AUC | Multiclass AUC | R² | Relative loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nine, two splits | 0.41839 | 0.78937 | 0.99619 | 0.65811 | 0.48923 |
| 48, two splits | 0.36359 | 0.80703 | 0.95105 | 0.71529 | 0.51969 |

The [original #367 comparison](../rehearsal/rising/results.md#original-tabarena-skill)
has a different query set. On that protocol Rising scored 0.36199. Use
the same task, scope, query identities and clock when comparing two
checkpoints. The new paper-size model has no paid training observation.

The inline panel uses 256 fixed synthetic problems and covers all row
caps with eight features. The A100 sends no real inputs through the
training path. A separate local process evaluates development snapshots
after release. It caches the full-precision aggregate scores and checks
their binding before reuse. Only matching receipts permit continuation.
See the [review protocol](../rehearsal/rising/offline.md) for the stop
and retention rules.

## Debrief

Ask which facts would justify starting the next stage. Look for actual
hardware clocks, an approved development review, finite optimizer states,
the graph and table census and the remaining budget. A successful local
replay checks wiring. A high projected MFU, high peak VRAM or a promising
single score cannot substitute for these observations.

## Finding learnable weaknesses

The [adaptive sampling lesson](adaptive.md) shows how to identify
predictable problems that the learner still misses, test the selection
rule on fresh synthetic tasks, and audit how many selected tables
actually reached an optimizer step.
