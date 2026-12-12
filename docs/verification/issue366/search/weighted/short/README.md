# Can we shorten the context without losing support?

Each context uses 64 queries, independent training draws and a new native
anchor at that shape. All profiles propose 1,200 tables. The catalogue
variants use the same positions and family weights as the original comparison.
A different context also changes the upstream and catalogue seeds. Use
[the paired sweep](../README.md#short-context-stress-test) to isolate the
effect of withholding labels on the earlier tasks.

[Exact commands and address ranges](run.md) · [Reconstructed I2 classifier](i2.json)

## Fresh panels

The final two columns report **mean feature hits**, each over 100 resamples
of 14 classification and three regression datasets. The real rows are
resampled at the indicated context. They are the same [17 datasets](../extra_real.md)
across all panels. Comparisons are paired within a context. Real hits never
change the synthetic ranking. A win on a few tables does not establish
benchmark superiority.

| Context | Recipe | Scored | Delivered | Clf / reg coverage % | ET / scored clf | Weak | Clf hits / 14 | Reg hits / 3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [192](192.json) | native | 1200 | 720 | 86.23 / 88.81 | 443/800 | 243 | [7.42](192-real.json) | 0.42 |
| [192](192.json) | incumbent | 1200 | 1123 | 85.55 / 88.81 | 772/800 | 2 | [8.37](192-real.json) | 1.58 |
| [192](192.json) | plus6 | 1198 | 1095 | 82.39 / 87.00 | 754/798 | 15 | [8.47](192-real.json) | 1.61 |
| [192](192.json) | balanced6 | 1198 | 1097 | 84.20 / 86.28 | 755/799 | 16 | [8.41](192-real.json) | 1.72 |
| [256](256.json) | native | 1200 | 809 | 86.07 / 89.55 | 508/800 | 211 | [9.31](256-real.json) | 0.73 |
| [256](256.json) | incumbent | 1200 | 1120 | 83.37 / 83.62 | 784/800 | 4 | [8.98](256-real.json) | 1.45 |
| [256](256.json) | plus6 | 1199 | 1092 | 84.82 / 82.58 | 763/799 | 15 | [9.08](256-real.json) | 1.41 |
| [256](256.json) | balanced6 | 1199 | 1091 | 83.99 / 83.62 | 762/799 | 13 | [9.13](256-real.json) | 1.46 |
| [384](384.json) | native | 1200 | 803 | 86.83 / 88.67 | 501/800 | 208 | [8.22](384-real.json) | 1.60 |
| [384](384.json) | incumbent | 1200 | 1140 | 84.43 / 85.67 | 791/800 | 2 | [8.60](384-real.json) | 1.61 |
| [384](384.json) | plus6 | 1200 | 1124 | 84.23 / 84.33 | 779/800 | 13 | [8.66](384-real.json) | 1.64 |
| [384](384.json) | balanced6 | 1200 | 1115 | 83.03 / 84.00 | 771/800 | 19 | [8.77](384-real.json) | 1.58 |
| [192-repeat](192-repeat.json) | native | 1200 | 737 | 87.31 / 89.01 | 449/800 | 225 | [8.90](192-repeat-real.json) | 1.45 |
| [192-repeat](192-repeat.json) | incumbent | 1200 | 1117 | 84.19 / 86.81 | 772/800 | 3 | [8.12](192-repeat-real.json) | 0.88 |
| [192-repeat](192-repeat.json) | plus6 | 1198 | 1093 | 83.74 / 87.91 | 753/798 | 13 | [8.14](192-repeat-real.json) | 0.86 |
| [192-repeat](192-repeat.json) | balanced6 | 1198 | 1080 | 85.97 / 89.38 | 744/798 | 22 | [8.08](192-repeat-real.json) | 0.88 |

## Decision

Keep the original 614-row [fallback](../README.md) frozen. At 192, the
seven-family base cleared the synthetic floors on the first independent
panel while the 11-family mix achieved 84.20% classification coverage. At
256 and 384 no challenger cleared 85% classification coverage. At 256 all
three challengers trailed native on the classification table audit. At 384
all three did better on classification, with little separation on regression.
The real comparison is exploratory and cannot qualify a context or replace
the hundreds-of-datasets metadata analysis.

The shorter schedule does not address widths above 64. Width 128 and
the two reserved 4,096-row mechanism combinations remain outside discovery.
No result justifies expanding the production shape envelope or changing
the class law without a new comparison. Reconstructed I2 classification
also remains [below the bar](run.md#separate-reconstructed-i2-classification-witness).

At 192 the repeat reversed the early result. The seven-family base fell
to 84.19% classification coverage and balanced6 rose to 85.97%, passing
all four synthetic thresholds. All three challengers then trailed native
on both real tasks. No short configuration showed repeatable superiority.
