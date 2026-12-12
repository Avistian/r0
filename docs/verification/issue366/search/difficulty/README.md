# Does adding noise improve the training mixture?

[Six-panel frontiers and follow-up challengers](../frontier/README.md)

[Follow-up experiment separating label noise, column removal and visible-input targets](ablation.md)

**Keep the seven-family fallback from the [four-panel comparison](../robust/README.md).
Eligibility stays on HOLD.** Adding label noise only to graph classification
won the discovery search but missed the 85% coverage threshold on the
first fresh panel. Applying noise everywhere reduced coverage of probe
patterns. There is no basis to move to learner comparisons.

[Search freeze](frozen.json) · [Decision](decision.json) · [Reconstruction](replay.json) ·
[Exact protocol](run.md) · [Storage and replay measurements](storage.md)

The [base recipe](../robust/best.json) still uses 52% graph-augmented
proposals. This experiment tries three interventions per family while
keeping proposal weights fixed. All 2,187 settings were distinct in
the four discovery panels. Of these, 1,926 met the volume, ET and weak
classification limits across the four. None also cleared both
lower-tenth coverage floors throughout. The search therefore retained
the strongest challenger and required two new confirmations to
change the fallback.

* **0000000** is the previous fallback without intervention.
* **2000000** changes graph classification only. It samples a probability
  between 2% and 46% per table and replaces labels at that rate with
  draws from the context class distribution. A replacement can match
  the old class.
* **1111111** adds moderate noise across families. **2222222** also
  varies missingness, quantization and visible columns on selected
  non-core tables. All variants retain original graph regression.

Each panel has 1,200 attempts per profile. Show classification then
regression in each pair. The primary feature comparison uses permutation
366 and the lower tenth uses 20 matched permutations. Probe coverage
measures the median fraction of native anchor patterns covered in
four-dimensional probe score space. This is a synthetic difficulty check.
It cannot establish downstream quality.

## Synthetic confirmation

| Panel | Intervention | Delivered | Feature coverage % | Lower tenth % | Probe coverage % | ET / 800 | Weak / 800 |
|---|---|---:|---:|---:|---:|---:|---:|
| 36750 | native | 873 | 89.40 / 83.67 | 88.83 / 82.63 | 86.38 / 85.33 | 573 | 192 |
| 36750 | 0000000 | 1152 | 86.29 / 83.00 | 82.78 / 82.63 | 63.62 / 78.17 | 797 | 4 |
| 36750 | 2000000 | 1129 | 84.83 / 83.00 | 83.16 / 82.63 | 65.27 / 78.17 | 774 | 17 |
| 36750 | 1111111 | 1144 | 86.11 / 83.00 | 83.66 / 82.63 | 55.58 / 78.67 | 789 | 10 |
| 36750 | 2222222 | 1112 | 81.35 / 82.67 | 81.33 / 80.97 | 55.21 / 79.33 | 762 | 25 |
| 36760 | native | 864 | 87.82 / 92.16 | 87.45 / 92.16 | 86.81 / 87.46 | 545 | 219 |
| 36760 | 0000000 | 1140 | 88.38 / 87.77 | 85.96 / 88.06 | 62.45 / 75.55 | 798 | 4 |
| 36760 | 2000000 | 1113 | 85.98 / 87.77 | 85.13 / 88.06 | 64.67 / 75.55 | 771 | 21 |
| 36760 | 1111111 | 1136 | 86.53 / 87.77 | 85.04 / 88.06 | 52.40 / 76.80 | 794 | 9 |
| 36760 | 2222222 | 1101 | 85.06 / 83.70 | 83.36 / 85.24 | 50.92 / 77.43 | 762 | 26 |

## External checks after the decision

| Panel | Intervention | OpenML 394 / 103 | CC18 72 | BeyondArena 98 / 44 | TabArena 38 / 13 | Local rows 14 / 3 |
|---|---|---:|---:|---:|---:|---:|
| 36750 | native | 222.0 / 75.0 | 41.0 | 30.0 / 20.0 | 29.0 / 11.0 | 7.76 / 0.47 |
| 36750 | 0000000 | 230.4 / 75.0 | 41.8 | 30.4 / 20.0 | 29.0 / 11.0 | 9.25 / 0.65 |
| 36750 | 2000000 | 231.2 / 75.0 | 41.9 | 30.5 / 20.0 | 29.0 / 11.0 | 9.28 / 0.65 |
| 36750 | 1111111 | 230.4 / 75.0 | 41.8 | 30.4 / 20.0 | 29.0 / 11.0 | 9.29 / 0.65 |
| 36750 | 2222222 | 263.8 / 80.3 | 45.2 | 33.0 / 20.4 | 29.2 / 11.0 | 9.35 / 0.69 |
| 36760 | native | 222.0 / 75.0 | 41.0 | 30.0 / 20.0 | 29.0 / 11.0 | 9.40 / 1.54 |
| 36760 | 0000000 | 222.0 / 75.0 | 41.0 | 30.0 / 20.0 | 29.0 / 11.0 | 8.51 / 1.11 |
| 36760 | 2000000 | 222.0 / 75.0 | 41.0 | 30.0 / 20.0 | 29.0 / 11.0 | 8.66 / 1.11 |
| 36760 | 1111111 | 222.0 / 75.0 | 41.0 | 30.0 / 20.0 | 29.0 / 11.0 | 8.47 / 1.11 |
| 36760 | 2222222 | 268.7 / 80.5 | 45.7 | 34.5 / 22.1 | 29.0 / 11.0 | 8.28 / 1.09 |

OpenML, CC18 and BeyondArena count width and missingness cells with
five or more synthetic neighbors. CC18 is included in OpenML and other
origins can overlap. TabArena uses the [published 51 descriptors](../robust/tabarena.csv)
from [Table B.2](https://arxiv.org/pdf/2506.16791#page=40) under the
[previous width and class rule](../robust/README.md). Local rows
report mean matches over 100 resamples of 14 classification tables
and three regression tables. All five columns are diagnostics. Only
the last uses actual feature rows.

Review [panel 36750](36750.json) and [panel 36760](36760.json) for
scores before and after filtering, matched denominators, weak draws
and learnable mass outside the anchor. Inspect the fallback by family
([36750](families-36750.csv), [36760](families-36760.csv)) and by
requested shape ([36750](shapes-36750.csv), [36760](shapes-36760.csv)).
The incumbent and 2000000 share the same regression draws. Changes
in classification support can arise from changed rejection and thus
matched sampling even when the underlying features are identical.

## What explains the earlier regression misses?

An [independent decomposition](regression.json) reproduces the earlier
four panels' hit counts exactly. For each missed context, divide each
descriptor's squared standardized difference from its nearest sampled
synthetic neighbor by the total squared distance, then average the
fractions over misses within the panel.

* On Sberbank housing, width accounts for 96.0–96.4% of the fallback's
  distance. All four panels have zero hits for both native and fallback.
  The table has 392 features and lies outside even a 256-feature design.
* On California housing the combined contribution of skew and tail
  frequency ranges from 59% to 76%. House is less consistent across
  panels. In 36730 effective rank contributes 35.6% of the distance.
  These fractions describe the chosen metric. They do not establish
  causes of predictive errors.

## Remaining limits

The expanded audit still uses 1,024 rows, context 614 and nominal
widths 8–64. Changing target noise cannot by itself expand the width
range. The external upstream sampler and the reconstructed I2 path
have separate costs. I2 speed, real-data superiority, mechanism transfer
and end-to-end production delivery remain open. No learner ran.

The incumbent beat native on both local tasks on 36750 and lost on
both on 36760. This does not establish a repeatable advantage.
The strongest feature changes (2222222) increased five-example support
on OpenML by 41.8 and 46.7 classification datasets over native on the
two panels. Weak draws exceeded 3% on both. Because this branch combines
noise with feature changes, a separate feature-only experiment is needed
to attribute either change. Keep the 51 TabArena descriptors separate
from row evidence.

Raw reconstruction compared 4,800 observations across both recipes
and both panels. There are 3,232 distinct identities because only the
416 graph classification slots per panel differ. The incumbent's lower
tenth on 36750 was 82.78% classification. Its primary passes on the
fresh panels therefore leave sensitivity to subsampling open.
