# A fixed transformer for screening synthetic mixtures

The candidate is one 1,930,537-parameter shared transformer with label
initialization. It learns from context on the four-source blend. Use the
longer context for the next matched training diagnostics. The
[training distribution study](observations.md) checks whether this is
enough to choose a mixture.

The [original #367 decision](../decision.md) still specifies a different
learner and 2,500 updates. The experiments here use fresh weights and
separate schedules. A mixed checkpoint already contains examples from
every source and cannot serve as a fair starting point for individual arms.
No arm wins based on these results.

## What changes with context length?

[Aggregate results and fingerprints](context-study.json) ·
[Verifier](context_study.py) · [Local reproduction](replay.md)

All runs have the [same transformer](README.md), AdamW at 0.0005,
gradient clipping at 1, FP32 CPU execution and four tables per update.
Each table contributes 32 query targets. The four generators have equal
shares. Schedule v2 preserves the Equal-weight declared vocabulary. The
other arms use observed context labels inside a capacity of ten. Seeds A
and B are 36701 and 36702, changing both initialization and draw order.

We train 768 updates at context 96. Two branches start from exactly the
same weights and AdamW state and see the same next 512 tables in the same
order. Short keeps 96 context rows. Long uses 512 on those last 128
updates. Both finish at 896 updates, 3,584 tables and 114,688 scored labels.
Short sees 344,064 context rows and Long sees 557,056. This isolates the
extra context at fixed labels and updates. Compute differs. The 1,536-step
branch keeps 96 context rows throughout. Its first 896 updates reproduce
the Short metrics exactly. The two 1,536-step runs share 1,799 sources.

The verifier checks the final weight fingerprints, parent checkpoint
digests, history, schedule ordering, exposure and source separation.
Training uses blocks 86–93. Block 94 positions 0–63 are for routine
validation. Skip another 704 tables from prior studies. The new evaluation
uses positions 768–1,151 with 96 tables per arm. These tables share a
generator block with earlier validation. Reserved block 95 contributes
no outcomes. The real development panel has been used repeatedly for
diagnosis and is separate from all synthetic training inputs.

## Results at 512 context rows

Lower is better. The two Brier columns sum squared errors over all
classes. Regression reports RMSE divided by the standard deviation of
the 512 context labels. The same scale applies to both predictions when
testing 96 and 512 rows. The constant predictor uses empirical frequencies
or the context mean. Shuffling breaks row-label correspondence once per
table while preserving the label distribution.

| Run | Binary (38) | Multiclass (199) | Regression (147) |
|---|---:|---:|---:|
| Constant | 0.4368 | 0.7536 | 1.0107 |
| A, 768 | 0.2535 | 0.6247 | 0.8671 |
| A, Short | 0.2611 | 0.6195 | 0.8282 |
| A, Long | 0.2394 | 0.5996 | 0.8109 |
| A, Long with shuffled labels | 0.4606 | 0.7942 | 1.0625 |
| A, 1,536 | 0.2604 | 0.6008 | 0.7858 |
| B, 768 | 0.3175 | 0.6420 | 0.8743 |
| B, Short | 0.2734 | 0.6463 | 0.8914 |
| B, Long | 0.2615 | 0.6270 | 0.8608 |
| B, Long with shuffled labels | 0.4363 | 0.7893 | 1.0424 |
| B, 1,536 | 0.2471 | 0.6090 | 0.7774 |

Long improves all three means on both seeds. Paired differences favor
Long on 27/38, 128/199 and 89/147 synthetic tables. At evaluation context
96 the differences are smaller and all three intervals include zero.

## Transfer to the 48 development datasets

Positive means lower error after the change. Classification reports mean
Brier reduction. Regression reports the median per-dataset relative RMSE
reduction in original units. The verifier pairs by dataset, source and
split hash. It averages the two differences per dataset, then resamples
datasets within task 10,000 times for descriptive 95% percentile intervals.
These intervals condition on the two seeds, and do not capture uncertainty
from earlier development choices.

| Change | Binary (29) | Multiclass (7) | Regression (12) |
|---|---:|---:|---:|
| Short to Long | +0.0043 [−0.0005, +0.0092] | +0.0256 [+0.0111, +0.0421] | +5.33% [−0.99%, +8.36%] |
| 768 to 1,536 short updates | −0.0126 [−0.0211, −0.0041] | +0.0336 [+0.0118, +0.0557] | +9.87% [+6.38%, +17.05%] |

Doubling short-context exposure helps all three synthetic means but
regresses on development binary classification. The binary change differs
by seed, −0.0537 on A and +0.0284 on B. A single learning curve or a
one-seed ranking could give a misleading answer.

## A separate test of capacity

A [diagnostic continuation](rule_control.py) gives seed A at 768 updates
only fresh nonlinear and categorical equality tasks for 512 additional
updates. Each update uses one new draw of each rule with both label
mappings. On separate draws the [recorded](rule-control.json) nonlinear
Brier improves from 0.4971 to 0.3736. Categorical equality improves
from 0.4463 to 0.4286. General multiclass and regression validation
deteriorate. This run deliberately overrepresents two binary rules and
does not supply a reference checkpoint.
