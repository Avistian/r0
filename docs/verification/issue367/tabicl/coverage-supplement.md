# Filling the gaps left by the 64-column graph draw

The [input audit](task-inputs.md) found missing values on 11 of the 48
development datasets and more than 64 inputs on seven. The first
[balanced graph draw](graph-training.md) has neither. The
[earlier generator study](../../issue366/search/strata/paired-results/regression.md)
also found that replacing weak responses removed most hard regression
tasks. Generate **additional** synthetic inputs and retain the original
baselines so we can measure the effect.

## A separate draw with known coverage

The [request policy](../../../../scripts/mixture367/coverage_policy.py)
uses fresh addresses starting at 20,000. Each block of 96 requests
crosses three task types, four width bands and two observation conditions.
There are four requests per combination. Positions determine the task,
class count, width request, categorical columns and their level ceilings,
masking mode, rare-class requirement and difficulty requirement. A new
attempt changes the graph and its random observations within that
position. It cannot change the requested coverage.

| Property | Requests in each 96 | Check on observed data |
|---|---:|---|
| Binary, multiclass, regression | 32 each | Every declared class appears on each labeled window |
| 2–4, 5–24, 25–64, 65–256 features | 24 each | Width stays within the assigned band after removing constants |
| Categorical | 72 | At least one typed column survives, with some all-categorical tables requested |
| Missing inputs | 48 | A missing context value, including in categorical features when present |
| Less than 20% minority in all four contexts | 16 binary | 32 to 612 minority labels out of 3,072 |
| Useful and hard on a context probe | 8 regression | Boosted-tree error reduction at least .02 and below .15 |

The [driver](coverage_draw.py) uses the pinned graph prior to produce
features and responses together. It preserves those responses. The
ordinary graph filter, signal test, target alias checks and training
window checks remain active. Require at least half the labeled feature
vectors to be distinct before and after masking, including in each
training window. This stops random masks turning a handful of repeated
inputs into apparently diverse training examples.

Half the masked requests use independent missingness. The rest make
the probability of a missing cell depend on one always-observed feature,
using the empirical distribution of that feature on the labeled rows.
Each query uses its own observed value and the context fit. Neither
rule uses a target. Mask rates of .004, .025, .10 and .26 are nominal.
The conditional rule leaves one column unmasked. The surviving tasks
can have a different distribution.

The upper acceptance band nominally extends to 256 columns. In this
version of the policy, wide requests use 85–128 or 150–192 columns.
Dropping constant predictors can reduce those widths. None of the
additional draws tests 193–256 active columns.

## What counts as a hard problem?

Use a 24-tree LightGBM regressor and squared error reduction against
the mean of 614 labeled examples. Score 410 different examples.
The difficulty requirement applies only to designated regression
positions. On all accepted regressions repeat the measurement on a
second disjoint group of 1,024 labeled rows. Retain all second scores,
including cases that become easy or unpredictable. The ordinary
signal filter sees the full context, so this second sample is a
stability check. Actual training queries remain outside selection.
The procedure cannot establish transfer to new datasets.

The [first 96 positions](pilot-audit.json) filled all 96 slots in
648 proposals. There are 24 wide tables, five of them above 128
features. Of 48 masked tables, 36 have at least one masked category.
The four supports per table yield 80 imbalanced binary windows out of
128. All 384 windows and 98,304 query targets pass the packing checks.
Only three of the eight selected regressions stayed inside the original
difficulty band on the second sample. Two became weak and three easier.
The median reduction on that sample was .09273. Do not count all eight
as reliably hard or discard the five whose scores moved.

## Reproduce and inspect

Use the [local generation environment](graph-training.md). The first
96 positions test the policy. Positions 96–479 form a further four
blocks. Each position gets at most 128 proposals. Record all rejections
and report unfilled positions. Keep the results separate from the
10,000-table graph control and the 192 development graphs.

```bash
doc=docs/verification/issue367/tabicl
mkdir -p "$OUT/supplement"
folders=()
for bounds in 0-48 48-96 96-288 288-480
do
  d="$OUT/supplement/supp-$bounds-1"
  folders+=("$d")
  env -u PYTHONPATH PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 "$VCPU" -s -P -B \
    "$doc/coverage_draw.py" --upstream "$SRC" --start "${bounds%-*}" \
    --stop "${bounds#*-}" --attempts 128 --out "$d"
done
python "$doc/coverage_receipt.py" --out "$OUT/supplement-audit.json" "${folders[@]}"
```

The [reader](coverage_receipt.py) verifies the proposal sequence,
program identities, episode hashes, category levels, target vocabulary,
window membership, observed missingness and finite packed values.
A successful audit means the recorded examples are usable. The counts
and remaining gaps determine whether they cover the requested cases.

## Additional imbalanced binary examples

The full graph draw has 4,332 of 13,336 binary windows below 20%
minority prevalence, compared with 16 of 29 [development datasets](task-inputs.md).
The [binary supplement](coverage_rare.py) takes the designated rare
positions from 12 further periods of 384 requests. These positions
precede graph generation and all feature and response values. They
use exactly the same sampling code, filters and record format. There
are 768 positions. Each width band has 192, including 96 with
missingness and 144 with at least one requested categorical column.
The cap remains 128 proposals per position. Count unfilled positions.
This draw leaves the balanced graph control unchanged.

```bash
rare=()
for start in 9600 10752 11904 13056
do
  stop=$((start + 1152))
  d="$OUT/supplement/rare-$start-$stop-1"
  rare+=("$d")
  env -u PYTHONPATH PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 "$VCPU" -s -P -B \
    "$doc/coverage_rare.py" --upstream "$SRC" --start "$start" \
    --stop "$stop" --out "$d"
done
python "$doc/coverage_receipt.py" --out "$OUT/rare-audit.json" "${rare[@]}"
```

### Recover a stopped binary draw

If a local worker stops, retain its directory as `PREVIOUS`. Use a new
output directory at the original position in the four-directory list.
The [restart tool](coverage_restart.py) checks the source programs and
environment, every saved request, the ordering of attempts, and all
accepted payload digests. It repeats the incomplete position from its
original seed and requires every recorded rejection to match byte for
byte. A partial line fails verification. In that case preserve the
original directory and regenerate that range separately.

```bash
PYTHONPATH="$PWD/$doc:$PWD/scripts/mixture366:$PWD/scripts:$PWD/scripts/mixture367:$PWD/src" \
  PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 "$VCPU" -s -P -B \
  "$doc/coverage_restart.py" --source "$PREVIOUS" --out "$d" --upstream "$SRC"
```

Apply the full receipt check above after all four ranges finish. A
successful restart verifies the prefix. The receipt checks the complete
sequence including unfilled positions and the resulting examples.

## What actually reached the candidate bank

| Draw | Proposals | Tables | Categorical | With missing cells | Over 64 inputs | Imbalanced binary windows |
|---|---:|---:|---:|---:|---:|---:|
| [Mixed](supplement-audit.json) | 3,883 | 480 | 360 | 240 | 120 | 396 |
| [Rare binary](rare-audit.json) | 10,534 | 767 | 575 | 383 | 192 | 3,068 |
| [Wide](wide-audit.json) | 3,702 | 512 | 384 | 256 | 512 | 0 |
| Total | 18,119 | 1,759 | 1,319 | 879 | 824 | 3,464 |

The three draws contain 927 binary, 416 multiclass and 416 regression
tables. All 7,036 windows passed the packing checks. The supplements
provide 1,801,216 query targets before the mixture search. The
[search](matched-search.md) can retain different subsets in different
recipes. Use the chosen windows when reporting training exposure.

One rare binary position did not fill. Offset 12,399 corresponds to
absolute address 32,399. It requested 27 categorical predictors with
independent missingness at rate .004. Of 128 proposals, 110 lost too
many columns, 13 missed the minority band, and two lacked a context
class. The other three failed the signal, input diversity and class
alias checks respectively. We kept the rejection records and left
that slot empty. No replacement was taken from another part of the
design. All 767 accepted binary tables met the minority requirement
in every training window.
