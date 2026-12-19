# What the fresh and released predictors learn from context

The [10,000-step models](window-results.md) learn from labeled examples.
The main gaps to the released weights on controlled synthetic tasks
involve **interactions, missingness and nonlinear structure**. These
results suggest tasks to investigate. The effect of adding a generator
on real transfer needs its own training experiment.

Use the same r0 implementation, score, input packer and 32-level
category limit for each predictor. The released parameters enter
[the checked inference path](released.md) only. Both other models
started from scratch. Each predictor runs separately. Average scores
after evaluation and keep the two seeds paired on the same tables.
The released reference in this analysis differs from the upstream
package that supplies the main real-data comparison.

## Eight mechanisms

The [paired results](control-panel.json) cover 192 independently
constructed tasks. There are eight draws for each of three tasks
and eight mechanisms. On the [relative skill scale](evaluation-mix.md),
zero denotes the context constant and one denotes perfect predictions.

| Mechanism | Fresh A | Fresh B | Released through r0 |
|---|---:|---:|---:|
| Linear | .7877 | .7873 | .9655 |
| Nonlinear | .3348 | .3735 | .8561 |
| Many nuisance columns | .7408 | .7672 | .8583 |
| Lookup, eight levels | .8023 | .8697 | .9998 |
| Lookup, 320 levels | −.0075 | −.0035 | .0239 |
| Category changes a numeric effect | .1490 | .1644 | .7953 |
| Informative missingness | .3724 | .4098 | .9495 |
| Novel levels with numeric signal | .3845 | .4121 | .6893 |
| **Mean** | **.4455** | **.4726** | **.7672** |
| Shuffled context labels | −.0115 | −.0119 | −.0025 |

The fresh pair trails the released predictor by .3082 on average.
The paired 95% interval for fresh minus released is [−.3215, −.2946].
Correct context labels outperform shuffled labels on 184, 182 and 191
tables for A, B and the released weights. On the 320-level lookup,
pooling obscures most values even when all appear in the labeled
context. The [vocabulary test](vocabulary.md) isolates this limitation.

[The comparison](control_panels.py) verifies the predictor fingerprints,
table ordering, identities, baselines, and 48 lookup scores from the
independent vocabulary experiment. Each of 10,000 bootstrap replicates
resamples tables within task and family and keeps all predictions on
the selected table together. There are only two training seeds.
Neither panel supplies training data or protected confirmation scores.

## Context size under noise

The [second panel](control-stress.json) fixes 128 queries and provides
either the first 192 or all 768 labeled rows. All four predictors see
the same tables. The 144 signal tables cover tree splits, dense numeric
relations, rare categories, clusters, long tails and missing values.
The 24 null tables have no feature signal and enter a separate average.
Widths are 12, 24, 48 and 96. For classification the first four draws
use equal class mass. The other four set the first class to 6–16% before
class permutation. The two regimes match widths and use different tables.

| Predictor | Labeled rows | Binary | Multiclass | Regression | Mean | Null |
|---|---:|---:|---:|---:|---:|---:|
| Fresh A | 192 | .0309 | −.0497 | .1702 | .0505 | −.1467 |
| Fresh B | 192 | .0416 | −.0464 | .1669 | .0540 | −.1447 |
| Boosted tree | 192 | .1781 | .0673 | .2375 | .1609 | −.0888 |
| Released through r0 | 192 | .2996 | .2423 | .3580 | .2999 | −.0113 |
| Fresh A | 768 | .2311 | .1767 | .2751 | .2276 | −.0134 |
| Fresh B | 768 | .2450 | .1772 | .2861 | .2361 | −.0104 |
| Boosted tree | 768 | .3344 | .2019 | .3773 | .3045 | −.0596 |
| Released through r0 | 768 | .4084 | .3470 | .4598 | .4051 | −.0027 |

Both fresh predictors improved on 140 of the same 144 signal tables when
given the larger context. The mean gain was .1796 [.1682, .1906]. At
768 labels the pair still trails the tree by .0726 [.0595, .0856] and
the released predictor by .1732 [.1601, .1866]. The shorter context
is especially hard for multiclass prediction. Both fresh models lose
to the constant on average. Training used 768 labels on every table.
The paired check changes both the number of examples and the length
input to the attention layers. It cannot separate these effects.

## Reproduce

Use the [10,000-step checkpoints and environment](replay-windows.md).
The tree and both 192-table reports can be reused if already present.
The [released run](check_released_panels.py) needs the pinned isolated
environment and the two local checkpoints in [the reference guide](released.md).
Outputs require fresh paths.

```bash
DOC=docs/verification/issue367/tabicl
for seed in a b; do
  tag=paper-v2-10000-$seed
  run=$OUT/../$tag
  while test -d "$run/continuation"; do run=$run/continuation; done
  python -m mixture367.tabicl_stress --run "$run" --out "$OUT/$tag-stress.json"
done
python -m mixture367.tabicl_stress --tree --out "$OUT/tree-stress.json"
HF_HUB_OFFLINE=1 "$OUT/official/venv/bin/python" -s -B "$DOC/check_released_panels.py" \
  --root "$OUT" --parts panel stress
for part in panel stress; do
  python "$DOC/control_panels.py" --root "$OUT" --part "$part" \
    --out "$OUT/control-$part.json"
done
```
