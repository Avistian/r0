# Why the first screen is excluded

All eight cells completed 7,500 updates. Seven regression models produced
nearly the same prediction for every query in a table. **No ranking from
this experiment is eligible.** Choosing the one surviving seed would mix
up training stability with the value of its attention layout.

## What exposed it

A model can minimize pinball loss by approximating the overall target
distribution. A finite loss or a plausible-looking set of quantiles does
little to establish that the predictions depend on the input. We saw very
little variation across regression queries on the development sets and
wrote a [diagnostic plan](../diagnostic-plan.md) after seeing that signal.

Take synthetic window four, which none of these small models saw in
training. Keep features, query truth and the 768 context labels fixed.
With the trained weights frozen, shuffle **which** context row gets each
label. A model using those associations should usually get worse. This
intervention preserves class frequencies and the target distribution.

Here are the 24 regression tables, averaged by table. Errors use the
context normalization. Spread is the median standard deviation of
predicted means divided by the query target standard deviation for each
table. The same 48 tables also included 12 binary and 12 multiclass tasks.
See [all intervention values](intervention.csv).

| Layout | Seed | RMSE | Shuffled RMSE | Spread |
|---|---:|---:|---:|---:|
| Original | 36701 | 0.956769 | 0.956769 | 0.00000388 |
| Original | 36702 | 0.957431 | 0.957433 | 0.00000425 |
| Interleaved | 36701 | 0.957630 | 0.957630 | 0.00000046 |
| Interleaved | 36702 | 0.735105 | 0.963625 | 0.655828 |
| Latent row | 36701 | 0.957190 | 0.957190 | 0.00000208 |
| Latent row | 36702 | 0.957110 | 0.957110 | 0.00000126 |
| Induced ICL | 36701 | 0.957423 | 0.957424 | 0.00000075 |
| Induced ICL | 36702 | 0.958689 | 0.958685 | 0.00000213 |

The context mean alone scored 0.956902. Shuffling changed each of
the seven failed regressors' RMSE by less than 0.000005. In contrast
all eight classifiers responded. Brier increased by at least 0.0823 on
binary and 0.0669 on multiclass. That is why an aggregate score could
hide this failure.

The [development spread table](spread.csv) shows the same split at the
last update. On the 12 real regression tasks, median spread was below
0.000010 for those same seven models and 0.6360 for the other model.
In fact, **84 of 96** regression dataset/model pairs had spread below
0.001. No binary or multiclass pair fell below 0.001 on its own
probability-based measure. This cutoff is descriptive.
All 1,152 original development prediction sets were replayed locally
across the opening, midpoint and final checkpoints. They never enter
the new ranking.

The [logged losses](losses.csv) tell a different story. In the first
control, pinball loss fell from 0.2785 over updates 1–500 to 0.2626
over 7,001–7,500. But final prediction spread on the synthetic diagnostic
was just 0.00000388. A training monitor needs both the loss and a measure
of conditional behavior. Each 500-update window averages over the updates
that actually included each specialist. A mixed update contributes to both.

For the first control, relative variation among queries dropped from
0.00619 entering the ICL stack to 0.000795 after its final normalization.
The 999 channels themselves varied little across queries, with median
relative variation of 0.000729. Averaging the channels alone cannot
explain the flat predictions. The [probe](../../../../scripts/architecture35/probe.py)
reports RMS deviation from the mean query vector relative to RMS vector
length at the two hooks. It also measures the across-query standard
deviation of each quantile, combined by RMS relative to the query target
standard deviation.

The archived #367 paper-width network is a useful check on this code.
On these same examples its RMSE rose from 0.443 to 0.959 after shuffling.
It trained through window four and used a different width, optimizer and
schedule. Its scores are **excluded** from architecture comparison.

## What changed next

The [repair protocol](../repair-plan.md) excluded the whole original
experiment. The new pilot compared two recipes at the same width, seed,
step and data order. Restoring #367's full FP32 Muon and cosine schedule
made the network sensitive to context and queries again. Scaling down
the residual initialization with fused AdamW failed the pilot. That
identifies a working training recipe. It does not isolate a single
optimizer component or show that AdamW always fails.

[Training](training.csv) and [capacity](hardware.csv) give the original
matched exposures, hardware and measured rates. [Spread](spread.csv)
tracks the local development panels. [Checkpoint identities](identities.csv)
bind the saved private predictions. The original snapshots, per-query
evidence and anonymous diagnostic reductions are retained locally.
The repaired comparison reuses both seeds and trains fresh checkpoints.
