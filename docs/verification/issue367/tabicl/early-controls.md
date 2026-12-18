# Which changes helped the small transformer?

Before comparing the larger learners we tested whether weak scores
could be traced to an easy training shortcut, the encoding or interference
between classification and regression. This is a retrospective check of
eight runs at 896 updates. The experiments have different parameter
counts and a shorter schedule than the [mixture study](matched-plan.md).

## Start with a controlled substitution

An input column can reveal a target through a one-to-one class translation
or an affine transformation. A validation average may hide this. The
[training screen](../../../../scripts/mixture367/mixture_schedule.py)
looks for these cases. On the existing schedules it marked
[64 out of 3,584 tables on seed A and 54 on seed B](replacements.json).
Replacements come from the same synthetic source. Both versions use
the same initial parameters and encoding. The validation and test
identities remain fixed.

Now ask what changes in the real development score. For each dataset
calculate the new skill minus the old skill, average over the two
seeds, then average the three task means. For the intervals, resample
datasets within task 10,000 times keeping the two seeds paired.

| Change at 896 updates | Seed A | Seed B | Mean change | 95% interval |
|---|---:|---:|---:|---:|
| Replace flagged sources, keep the same encoding | −.00077 | +.00090 | +.00007 | [−.00507, +.00555] |
| Replace rank encoding with the pair representation on the screened stream | +.15941 | +.13369 | +.14655 | [+.10587, +.19114] |
| Separate predictors on the screened stream with rank encoding | +.03301 | −.02424 | +.00439 | [−.01009, +.01914] |

The largest difference came from changing the representation. The
encoding comparison also changes model size from 1,930,537 to
2,014,716 parameters. The rank model has a balanced monitor and the
pair model uses the original monitor. The training stream is identical,
and both checkpoints were taken at the same fixed step. The two
separate predictors together have 3,319,153 parameters. Comparing the
last two rows directly would change more than one variable.

| Retained run name | Seed A skill | Seed B skill |
|---|---:|---:|
| `equivariant-pairs` | .23214 | .23047 |
| `clean` | .23137 | .23137 |
| `backbone` | .07195 | .09769 |
| `specialists` | .10496 | .07345 |

We retained the shortcut checks to protect training integrity. We have
little evidence here that removing these cases by itself increases
downstream skill. One seed makes separate predictors look helpful and
the other makes them look harmful. The later [larger transformer](from-scratch.md)
uses a different representation. This small experiment cannot determine
the best architecture at the larger scale.

## What 896 updates bought at the larger scale

The [56M-parameter runs](paper-learning-896.json) used separate task
predictors, the v2 layout and 3,584 tables per seed. They ran for 896
updates with their own schedule. They are separate from the checkpoints
of the longer, 10,000-update runs.

| Evaluation | Seed A | Seed B |
|---|---:|---:|
| [Same-generator validation](paper-synthetic-896.json), 384 tables | .30642 | .32472 |
| [Additional mechanisms](paper-panel-896.json) | .17179 | .18888 |
| [Real development](paper-real-896.json), 48 datasets | .17766 | .19719 |

On the 384 validation tables both seeds beat the version with shuffled
context labels on 378 tables. The mean advantage was .32563, with a
paired 95% interval of [.28213, .36836]. The validation mix had 38
binary, 199 multiclass and 147 regression tables. The task-balanced
mean gives each task one third of the weight.

The model was already using its context, yet it trailed the linear
control on real development data by .10522 on average. The paired
95% interval for that difference was [−.16811, −.05309]. A diagnostic
that confirms learning can still leave a poor predictor for comparing
training populations. Check the [error breakdown](paper-errors-896.json),
[longer contexts](paper-stress-896.json) and [longer training](window-results.md)
before attributing the difference to the choice of mixture.

## Reproduce the paired check

Use the original S1 source pools, the archived training reports in
`OUT` and the reference controls in `BASE`. The [audit](data_study.py)
checks the exact training stream and initialization where shared,
then verifies the pairing of the evaluations.

```sh
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/scripts/mixture367"
python "$DOC/data_study.py" --root "$OUT" --previous "$BASE" \
  --pool "$S1" --out "$OUT/replayed-data-study.json"
```

The [summary](data-study-summary.json) contains the contrasts.
The individual entries in `results` are split between
[seed A](data-study-a.json) and [seed B](data-study-b.json).
Combining these records reconstructs the original report.
Its SHA-256 is `e19f3c33a6233f2d78d7047ebfd7d6f51611413167e91b4b950e690b434f9ef2`.
