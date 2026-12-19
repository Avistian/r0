# If a confidence bound is near zero, check its numerical precision

The study compares six training recipes. Taking all pairs gives
6 × 5 ÷ 2 = 15 contrasts. To control the nominal family error rate
at 5% with two tails per comparison, the lower endpoint uses probability
0.05 ÷ (2 × 15) = 1/600. At 10,000 resamples that leaves just **16.67
draws in the expected lower tail**. One random seed may put a marginal
endpoint on the other side of zero.

Keep the [original decision](course_replay.py) fixed. The following
checks ask how closely the simulated endpoints represent the bootstrap
distribution. They use the same 48 datasets, predictions and training
seeds. They cannot measure generalization to new samples or undo reuse
of a development panel.

## 1. Preserve the pairing

For each dataset calculate the score of each model against the
constant. Average the two scores for each recipe. Draw 29 binary,
7 multiclass and 12 regression datasets with replacement in their
respective groups. Each draw keeps every prediction method aligned.
Average each group, give its mean one third of the weight, and subtract
the two recipes. Resampling individual queries would deal with a
different source of variation.

## 2. Repeat the numerical experiment

Run [the precision calculation](course_precision.py) next to
`course_replay.py` with the verified table and digest.

```sh
python course_precision.py errors.csv --sha256 365e7e6b586561622ab809a1c82cf9503c5a553a8592217fc77621563569c759 --out precision-recheck.json
```

A fresh random stream from seed 36796 generates 100 blocks of 10,000
draws. Record the number of blocks with a positive lower bound and
the endpoint computed from all 1,000,000 draws together. The count
of blocks above zero measures the reproducibility of this simulation
at its original size. It cannot tell us the probability of winning on new data.

## 3. Check the same tail without Monte Carlo sampling

Let `d` be the paired dataset difference after averaging the two seeds.
Within a task of size `n`, a bootstrap mean is a sum of `n` independent
draws from the empirical distribution of `d/(3n)`. Summing these terms
across the tasks gives the exact statistic of interest.

For each task, subtract its minimum and round each possible contribution
down to the nearest grid point of spacing `h`. The distribution of the
sum is a convolution. Compute it by multiplying the Fourier transforms
of the three discrete distributions, each raised to the number of draws
from its task. Pad the grid to prevent wraparound. After inverting the
transform and restoring the three offsets, every draw lies between its
rounded value and that value plus `48h`. This also brackets the
distribution's lower quantile, up to numerical roundoff.

The implementation uses 524,288 bins, checks the probability mass and
widens the bracket by a small floating-point tolerance. This is a
numerical check on a bootstrap percentile. The original decision uses
the sample percentile with linear interpolation from the registered
10,000 draws.

## 4. Interpret the result

| Challenger minus | Original lower endpoint | Blocks positive out of 100 | Million-draw lower endpoint | Convolution bracket |
|---|---:|---:|---:|---|
| Matched Native-heavy | −.001028 | 0 | −.001165 | [−.001168, −.001164] |
| Original equal | +.000079 | 81 | +.000115 | [+.000112, +.000117] |
| Matched equal | +.000428 | 83 | +.000118 | [+.000135, +.000140] |
| Matched History and Nine | +.002332 | 100 | +.002236 | [+.002230, +.002234] |
| All graphs | +.007794 | 100 | +.007453 | [+.007450, +.007458] |

The independent numerical checks agree on the signs of the five
adjusted lower bounds. The choice remains provisional because the
interval against Native-heavy includes zero. Notice how often the
estimated sign against the original control or matched equal would
change under 10,000 fresh draws. Even the million-draw estimate can
fall outside the narrow numerical bracket. Monte Carlo error and grid
rounding are different sources of error. The brackets here round
outward to six decimal places.

Read all fifteen contrasts in [the retained calculation](precision.json).
The `below_or_equal` field counts nonpositive simulated differences.
The `both_seeds` column checks actual training runs. Neither numerical
precision nor a favorable sample mean rescues a failed seed or task guard.
