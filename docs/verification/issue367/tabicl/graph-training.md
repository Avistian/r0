# A separate 10,000-table training pool

The [small trial](typed-graph.md) exercises the graph sampler, the feature
types and the training loop. This larger draw changes the underlying tasks.
It leaves the S1 publication, the fixed [source comparison](screen-plan.md)
and all previous checkpoints intact.

## Plan fixed before evaluating the new predictor

Use 208 complete 48-slot blocks and one extra slot for each combination
of requested width and category fraction. The [fixed addresses](../../../../scripts/mixture367/typed_schedule.py)
give the following design before the prior draws predictor or target values.

| Target or feature property | Planned number of tables |
|---|---:|
| Binary generated directly at the target node | 3,334 |
| Multiclass generated with 3 through 10 classes | 3,333 |
| Numerical target for regression | 3,333 |
| Each width of 8, 16, 32, 64 | 2,500 |
| Each categorical fraction of 0, ¼, ½, ¾ | 2,500 |
| Each combination of width and fraction | 625 |
| A node with a vocabulary ceiling above 32 | 2,500 |

These are requests. The [assembly check](graph_pool.py) verifies the
surviving features, true categorical counts, class support, disjoint rows
and hashes of every file. Report actual level counts, imbalanced supports
and rejected candidates. In particular a 320-value ceiling does not
guarantee 320 distinct values in a window. A quarter of the tables are
deliberately numeric only. This draw makes no missingness intervention.

Slots 0–431 belong to the separate pilot. Full-pool slots start at 768.
Each gets up to 128 proposals within its fixed cell. The final partial
block generates 48 slots, of which exactly 16 addresses are assigned
in advance. Report proposals across all generator runs, including those
32 extra slots. The selected pool must have all 10,000 assigned slots.
Any shortage prevents publication. A retry in one cell cannot change the
requests or random states in any other cell.

The [request audit](graph_profile.py) uses the 10,000 assigned slots
and their retries. It checks every selection against the published
index and counts surviving levels per requested ceiling. It checks the
identity, raw graph digest and serialized digest against the two
[pilot draws](typed-graph.md) and [development graphs](graph-holdout.md).
Keep these three earlier draws in the same local analysis directory
for this check.

On the completed publication, repeat the [category permutation check](graph_signal.py)
from the pilot. For each of the 10,000 graphs fit one depth-limited
decision tree on 2,304 support rows and score the remaining 768. Measure
the skill change under eight permutations of each feature group. Report
how often shuffling categories costs more than .01 skill. This diagnostic
never changes training eligibility. It measures the information available
to a simple tree within the original context. The separate
[graph development panel](graph-holdout.md) tests the trained models.

The [binary transfer check](binary-transfer.md) motivates a separate
breakdown by class balance. Count binary tables with zero, one to
three, or all four 768-row supports having a minority fraction below
20%. For example, 613 minority examples across 3,072 rows give
three supports with 153 and one with 154. Only the former count as
below 20%. For each group report the same tree scores and the change
after shuffling categories, giving every table one vote. Check the
total number of affected windows and the count with categorical
features against the independent [input audit](task-inputs.md).

On the revised [384-table pilot](graph-diversity.md), 34 of 128 binary
graphs had the minority below 20% on all four supports. The other 94
had zero such windows. Of the 34 graphs, 25 had categorical features.
Shuffling these features reduced skill by more than .01 in 13 of the
25 cases. The mean decline was .19291 and the median was .01335.
This measures signal available to a tree. The transformer gets a
separate check on new tasks. To reproduce the [pilot breakdown](graph-signal-binary-pilot.json)
add `--binary-supports` to the pilot's `graph_signal.py` command with a
new output file. The published training draw always reports this split.

### Change before publication and training

The [384-table check](graph-diversity.md) showed that some graphs produce
only a few distinct rows. Keep the original draw in `graph-candidate`.
Use the [context diversity rule](diverse_graph.py) for the separate
`graph-diverse` training draw. Apply this same change at both model
sizes and in the numeric-code control. Count replacements among the
10,000 assigned slots separately from the 32 unused addresses. All
earlier results retain their original selection.

### Results on the full draw

The [assembly record](graph-receipt-10000.json) counts 39,223 proposals
across 10,032 positions. The [assigned positions](graph-profile-10000.json)
used 39,137 proposals, with 1,267 tables replaced to satisfy the diversity
rule. This required 4,923 further proposals, already included in the
totals. The 10,000 selected tables have 268,790 active predictors,
including 92,300 categorical predictors. Three tables have only
categorical columns, 7,497 have both kinds and 2,500 have none.
There are 1,075 columns with more than 32 levels in the full support.
The identity checks cover the original publications, two pilot draws
and 192 separate development graphs.

On the [categorical signal check](graph-signal-10000.json), the
[depth-limited tree](graph_signal.py) fits on 2,304 labeled rows.
On the remaining 768 labeled rows, jointly permute the categorical
columns across rows, eight times. Mean skill falls by .22166 across
the 7,500 tables containing categories. The median drop is .04204.
For 4,767 tables the loss of skill exceeds .01. Some of these
predictors carry signal even when the learner sees only the support.
The tree measures information available to that predictor. A
transformer could still ignore the same features.

The [packing check](graph-values-10000.json) reads all 40,000 windows.
Among 10,240,000 queries, 140,943 (1.38%) already have a matching
feature row in their own raw support. Encoding increases that count to
166,210 (1.62%). The learner sees 52,102 categorical query cells with a
level absent from the corresponding support and 4,568 categorical
columns that are constant within one support. Of 13,336 binary windows,
4,332 have a minority below 20%. The 131 single-label classification
query sets still have multiple classes in their supports.

The [task breakdown](task-inputs-fresh.json) finds 3,152 binary windows
with both a categorical input and minority share below 20%. The
[single-split probe](binary-signal-fresh.json) reaches .80 skill on
2,155 of 13,336 binary windows and predicts 1,198 perfectly.
This motivates the [two-sample shortcut penalty](matched-search.md).
The [batch audit](batch-balance-typed.json) also measures how much
weight each task receives when its batch is reduced. Mean binary
weight per classifier update moved from 14.32% to 50.12% on seed A
and from 13.75% to 50.04% on seed B. This is a material change to the
optimization problem even at the same batch size and update count.

On all 3,333 multiclass tables, the [class adjacency measure](label-order.md)
falls from .03074 before index permutation to .00168 after permutation
(95% interval −.00350 to .00694). The [replay](label-order-fresh.json)
checks each support and query label against the inverse index mapping.
This result concerns class indices. No label was dropped or reassigned
to another row.

The [class-order check](label-order.md) identified a second issue in the
revised pilot. Draw one independent permutation of the class vocabulary
per assigned classification slot. Keep it across all four windows, both
training seeds, both model sizes and the numeric-code comparison. The
learner uses the permuted index for both labeled context and query loss.
Labels stay attached to their original rows. The synthetic publication
retains the original vocabulary for replay. Only the training schedule
carries the permutation. Regression, the original source mix and all
evaluation inputs keep their original interpretation.

## Where the filter overflowed

The original sampler stopped in the second batch. The first graph had
nonfinite cells. The next proposal, seed 604348417, had finite regression
targets with context magnitude up to 2.783 × 10¹⁹. Squaring the residual
from the context mean overflowed FP32 on 12 of 3,072 rows. The forest
residuals were finite. Substituting perfect forest predictions reproduced
the failure. Accumulating the already infinite squares in FP64 did too.
Scaling the targets removed the overflow in a diagnostic calculation.

The [recovery driver](recover_graph.py) leaves the original draws and
the FP32 acceptance test intact. It records that specific regression
filter exception as a rejected proposal with a raw digest and no episode.
All other exceptions still stop the batch. The next proposal failed
the predictability check. Attempt 3 passed and provided the only payload
for slot 1,361. The [single-slot replay](graph-1361.json) checks its
four disjoint windows and the counts of all four outcomes.

The third batch stopped at slot 1,730. Its [separate replay](graph-1730.json)
also starts with a nonfinite proposal. The second proposal, seed 604442881,
had a maximum absolute context target of 1.719 × 10²⁵. All 3,072 squared
residuals from the mean were nonfinite in FP32. The third proposal
failed the affine copy check. The fourth passed. The unmodified sampler
had written 643 proposal records and 194 complete payloads before this
failure.

The [replay for slot 4,334](graph-4334.json) includes a nonfinite graph,
a filter overflow and a successful proposal. The second proposal,
seed 605109505, reached a context magnitude of 1.704 × 10³⁰. Squaring
the residuals from the mean was nonfinite on all 3,072 rows. The
original log retained 362 proposals and 110 complete payloads. The
restart matched every retained record and file byte for byte. It
also reproduced all three proposals and the accepted file from the
separate replay.

The first proposal at slot 6,800, seed 605740800, reached a context
magnitude of 6.391 × 10²³. All 3,072 squares were nonfinite. The
[individual replay](graph-6800.json) records eight proposals, with
the last providing the sole accepted file. The original run had
already written 1,003 records and 272 payloads before this failure.
The restart reproduced every earlier record and file byte for byte,
then matched all eight new proposals and the accepted payload at slot
6,800 against the individual replay.

The first proposal for slot 8,060, seed 606063360, exposed a different
failure. The largest context magnitude was 9.950 × 10¹⁸. All 3,072
individual squared errors were finite for each predictor. The sums of
the FP32 errors, measured in FP64, were 3.094 × 10³⁹ for the constant
and 3.216 × 10³⁹ for the forest. FP32 cannot represent either sum. Both
FP32 means became infinite during summation. The [slot replay](graph-8060.json)
records the rejection and the success of the next proposal.
The recovered batch reproduced all 1,286 earlier proposal records and
380 payloads byte for byte. The two proposals at slot 8,060 and the
accepted file matched the [separate replay](graph-8060.json) exactly.

The check below reproduces the failure with the original driver. Using
`recover_graph.py` with a fresh destination reproduces the retained
result. The scripts use the offline environment defined below.

```bash
env -u PYTHONPATH PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 "$VCPU" -s -P -B \
  "$doc/typed_graph.py" --upstream "$SRC" --start 1361 --stop 1362 \
  --attempts 128 --out "$OUT/original-1361"
```

The first two affected batches replayed from the beginning. The first reproduced
all 603 earlier proposal records and all 209 payloads byte for byte.
The second reproduced all 643 records and all 194 payloads. At each
failure address, the subsequent proposals also matched the separate
single-slot replay. Each batch records the SHA-256 of the recovery
driver. The aggregate receipt retains those hashes and counts each
proposal once.

Three further batches stopped after receiving a termination signal.
We saved each partial directory and reran its original addresses from
the beginning. Batch 07 reproduced all 183 prior proposal records and
61 complete payloads. Batch 11 reproduced 597 and 178, and batch 21
reproduced 494 and 154. Every saved proposal line and every complete
file was byte-identical. Only the complete reruns enter assembly.

## What survives the filter

The [regression audit](graph_limits.py) separately checks each support
of 3,072 rows and each training window. For the raw support it computes
all squared errors from the mean and their FP32 mean. It also reports
the fraction of the FP32 maximum occupied by 3,072 × (2 × M)², where
M is the largest absolute support target. This bounds the exact squared
error sum for predictions inside the same range, including the mean
and convex averages of targets. The check covers all support rows
regardless of which rows have out-of-bag predictions.

For each 768-row context the audit fits the normalizer again, applies
the training loss's FP64 subtraction and division to the 256 queries
and casts the result to FP32. It checks the counts against the
independently packed views. The [pilot audit](graph-limits-fresh.json)
found 10 of 131,072 regression queries beyond 10 standard deviations
and none beyond 100. The largest was 22.39. No window is removed by
these diagnostics.

The [target value audit](target-support.md) counts how many different
numerical responses survive on each regression support, including
supports with only two distinct values. Only classification tasks
contribute to the binary task count.

## What the learner sees

Use the [same small transformer](second-scale.md) and its two original
seeds. The only configuration differences are the source and its index
hash. For each seed, permute the physical tables, use every row once
across four 768-context and 256-query views, and train from scratch
at batch four for 10,000 global updates. Each predictor gets one
task-specific update whenever a batch includes its task. The total is
40,000 views and 10,240,000 query targets per run. Both seeds use the
same fresh pool. This checks sensitivity to initialization and order on
one population of graphs.

Reuse the 64 synthetic validation examples and the 96 balanced examples
from block 94. Their membership and order are pinned. The new schedule
has an empty test list. Establish exact replay at steps zero, 5,000 and
10,000 and check training counts at each interval. For real development
evaluation reuse the 48 local datasets, single predictions and paired
task means from the source experiment. Compare the final steps. The new
sample changes the prior, task proportions, widths and observation types
together. An overall gain would not identify which change caused it.

## What do explicit categories contribute?

Repeat the small-model experiment on both seeds with
[`graph-codes-v1`](../../../../scripts/mixture367/nominal.py).
This restores the original integer code of each categorical value and
passes it through the ordinary numeric preprocessing path. For example,
the string "17" means the number 17 regardless of its position in the
compact dictionary. Keep the synthetic graph, class labels, feature order,
training order, optimizer and all 40,000 windows fixed. Both alternatives
get the same original validation and development inputs.

The [paired comparison](source_effect.py) checks initialization,
publication, ordering and per-interval training counts. Subtract the
numeric-code score from the typed score at step 10,000. Report both seeds
and the same paired dataset intervals and task slices as above. Treat
step 5,000 as descriptive. This isolates the presentation of categories
during training on this particular graph draw. It cannot say whether
generating fewer categorical nodes or fewer binary tasks would help.
These two additional trainings use local CPU only.

## Reproduction

Use the paths, offline environment and pinned prior in
[the generator replay](origins.md). Keep the results local. The table
files in `$OUT` are synthetic. `CONTROL` points to the original 10,000-step
control folder containing `schedule.json`. Use the `interrupted` child if
it holds that first schedule. Each batch can run independently.

Assembly and the packed value audit accept an optional `--workers`
count. The default is one. Workers only read the synthetic files. The
parent verifies digests, combines the counts and writes the publication
in address order. Repeating the 384-table pilot with two workers
reproduced the serial counts for all 393,216 query targets and the
[packed value audit](graph-values-fresh.json) byte for byte.

```bash
set -euo pipefail
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/scripts/mixture367"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
doc=docs/verification/issue367/tabicl
root="$OUT/graph-candidate"
checked="$OUT/graph-diverse"
pool="$OUT/typed-10000"
mkdir -p "$root" "$checked"
for i in {0..26}
do
  start=$((768 + 384 * i))
  stop=$((start + 384))
  if test "$i" = 26
  then
    stop=$((start + 48))
  fi
  target=$(printf '%s/s%02d' "$root" "$i")
  driver=typed_graph
  if (( (i >= 1 && i <= 5) || (i >= 9 && i <= 11) ||
        (i >= 15 && i <= 16) || (i >= 18 && i <= 21) ))
  then
    driver=recover_graph
  fi
  env -u PYTHONPATH PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 "$VCPU" -s -P -B \
    "$doc/$driver.py" --upstream "$SRC" --start "$start" --stop "$stop" \
    --attempts 128 --out "$target"
  python "$doc/audit_typed_graph.py" --root "$target" --out "$target.json"
  next="$checked/$(basename "$target")"
  env -u PYTHONPATH PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 "$VCPU" -s -P -B \
    "$doc/diverse_graph.py" --upstream "$SRC" --source "$target" --out "$next"
  python "$doc/audit_typed_graph.py" --root "$next" --source "$target" \
    --out "$next.json"
done
python "$doc/graph_pool.py" --workers 4 --root "$checked" --pool "$S1" \
  --control "$CONTROL" --out "$pool"
python "$doc/graph_profile.py" --root "$OUT" \
  --out "$OUT/graph-profile-10000.json"
python "$doc/check_graph_values.py" --workers 3 --published --root "$pool" \
  --out "$OUT/graph-values-10000.json"
python "$doc/graph_limits.py" --published --root "$pool" \
  --values "$OUT/graph-values-10000.json" --out "$OUT/graph-limits-10000.json"
python "$doc/graph_signal.py" --published --root "$pool" \
  --out "$OUT/graph-signal-10000.json"
for letter in a b
do
  label="cpu-v2-typed-$letter"
  run="$(dirname "$OUT")/$label"
  args=("$doc/train_candidate.py" --pool "$pool" --letter "$letter" --out "$run")
  python "${args[@]}" --plan-only "$OUT/$label-inputs.json"
  python -u "${args[@]}"
  python -u "${args[@]}" --verify "$OUT/$label-replay.json"
done
```

The [local runner](train_candidate.py) also supports `--resume` from
its own validated checkpoint. The separate [bounded paper-size trial](graph-probe.md)
requires an exact publication and bundle pin before a dry run can succeed.
The existing S1 conditions keep their original inputs and resource limits.
Use the [second-scale evaluation commands](second-scale.md) with
`mix=typed` for `tabicl_panel` and `tabicl_transfer`. Keep the two
seed predictions separate and the private query reports local.

For the numeric-code control use the same commands with
`label="cpu-v2-codes-$letter"` and add `--codes` to the `args` array
for all three calls to `train_candidate.py`. After the same independent
evaluation, compute the paired contrasts.

```bash
python "$doc/source_effect.py" --root "$OUT" --reference "$BASE/reference.json" \
  --scale cpu --candidate typed --control codes --out "$OUT/cpu-typed-minus-codes.json"
```
