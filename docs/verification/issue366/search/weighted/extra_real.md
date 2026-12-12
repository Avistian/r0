# Frozen proposal on additional real contexts

Compared balanced6 with the native baseline on 17 distinct local tables. Each of 100 paired draws (seeds 366–465) resamples 614 feature rows per table and equal counts of accepted synthetic tables within each task. A hit requires a synthetic neighbour within the nearest anchor’s third-neighbour radius. The anchor sets the scale and radius, so its own hit rate is descriptive.

| Task | Matched per pool | Real tables | Mean hits, proposal / baseline / anchor | Proposal wins / ties / losses vs baseline |
|---|---:|---:|---:|---:|
| classification | 539 | 14 | 9.95 / 10.42 / 10.72 | 11 / 42 / 47 |
| regression | 303 | 3 | 0.63 / 1.18 / 1.24 | 0 / 46 / 54 |

| Table | Width | Proposal hits | Baseline hits | Anchor hits |
|---|---:|---:|---:|---:|
| adult (1590) | 14 | 5 | 15 | 20 |
| bank-marketing (1461) | 16 | 54 | 77 | 91 |
| diabetes (37) | 8 | 90 | 100 | 100 |
| credit-g (31) | 20 | 97 | 100 | 100 |
| phoneme (1489) | 5 | 95 | 95 | 97 |
| churn (40701) | 20 | 95 | 95 | 95 |
| car (40975) | 6 | 100 | 98 | 96 |
| kc1 (1067) | 21 | 89 | 97 | 100 |
| blood-transfusion-service-center (1464) | 4 | 66 | 66 | 66 |
| electricity (44120) | 7 | 100 | 100 | 100 |
| MagicTelescope (44125) | 10 | 100 | 98 | 99 |
| higgs-small | 28 | 100 | 100 | 100 |
| ecom-offers | 119 | 4 | 1 | 8 |
| homesite-insurance | 299 | 0 | 0 | 0 |
| california | 8 | 13 | 18 | 28 |
| house | 16 | 50 | 100 | 96 |
| sberbank-housing | 392 | 0 | 0 | 0 |

Nine CC18 tables plus electricity and MagicTelescope use target-excluded OpenML features. Six array datasets use training features only, excluding metadata. Bank marketing and HIGGS each count once. Full widths are retained. The repeats reuse the same tables and synthetic banks. They measure sensitivity, not independent replication. No training, predictive evaluation or recipe selection.
