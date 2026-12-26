# Stage 4 candidate sources

**77 training candidates across 63 source groups. 34 reserve candidates across 30 groups. No source approved for training.**

This is a research shortlist for a possible classification experiment after Stage C. It does not change the ongoing training run. No new dataset was downloaded. The evidence consists of public catalog descriptions and documentation. A few publisher pages or search results displayed incidental samples. We discarded those snippets, including the Curitiba lead. No rows from previews entered the screen or the model.

The starting screen had 31 entries, eight tentative training groups and four reserve groups. The expanded screen keeps those decisions and adds more sources. Each related group stays on the same side. Counts are conservative groupings by origin and possible dependence, still subject to confirmation. Several sources in one group could be different tasks or publishers with overlapping events. Some unrelated publishers can still share entities or upstream data.

## What makes the cut

| Proposed use | Catalog entries | Groups | Binary proposals | Multiclass proposals |
|---|---:|---:|---:|---:|
| Investigate for training | 77 | 63 | 56 | 21 |
| Keep unseen for confirmation | 34 | 30 | 28 | 6 |
| On hold | 91 | 91 | — | — |
| Exclude for benchmark overlap | 8 | 8 | — | — |

The [Real-TabPFN study](https://arxiv.org/html/2507.03971v1#S3) selected 71 classification datasets with over 10,000 rows each and used 29 other datasets for evaluation. Counting entries by source in [Appendix A](https://arxiv.org/html/2507.03971v1#A1) gives **34 Kaggle and 37 OpenML**. Some entries have related names. Treat 71 as the paper’s reported count of datasets, with no assumption that all 71 represent unrelated upstream collections. Their [20,000 updates with one dataset per batch](https://arxiv.org/html/2507.03971v1#S4) reused the corpus. At one dataset per step, 20,000 / 71 is about 282 exposures per dataset on average. Actual frequencies may differ substantially. They limited a step to 20,000 rows, used AdamW with a reduced learning rate, linear warmup and cosine decay, and penalized movement away from their initial model with L2-SP. These choices describe their experiment. For r0 they would need their own control. Counting augmented views or repeated training steps as new sources would overstate coverage.

This shortlist also includes smaller datasets as possible transfer checks. Size, number of independent units, permitted uses, label prevalence, categorical coverage, missing values, leakage and overlap remain unmeasured unless explicitly stated in the source notes. Public availability alone does not establish reuse terms. No source is eligible merely because it appears here.

### Is this as much data as Real-TabPFN used?

We have **77 possible training tasks**, grouped into 63 potential sources under these assignments. **Zero** have passed all checks at the level of individual examples. We cannot claim a training corpus of the paper’s size. Some tasks may turn out to be too small even if their catalog lists millions of records. For example, [the UCI service desk archive](https://archive.ics.uci.edu/dataset/498/incident+management+process+enriched+event+log) contains 141,712 event records for 24,918 tickets. Repeated events from the same ticket belong together. Check related incidents before assuming that every ticket is independent.

The goal of the first round is to test transfer to previously unseen sources. We would first check one rare-event source, one less imbalanced binary control and one multiclass control. If even these fail to yield a stable evaluation, widen the search before spending on continuation. Hold the reserve aside until all choices are fixed. The proposed continuation covers classification. Regression needs its own evidence.

### First twelve to check, before any use

| Source | Why check this one first | What can go wrong |
|---|---|---|
| [Backblaze Drive Stats](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data) | Check a real rare failure event with right censoring and repeated units. | At-risk rows from a single fixed date per drive. Use prior SMART telemetry only. Exclude current failures, serials, disposal signals and future fields. Group by drive and cohort. Right-censor early disappearances without an observed failure. Measure the 90-day event rate separately. |
| [Financial product complaints](https://catalog.data.gov/dataset/consumer-complaint-database) | Test naturally rare late responses with high-cardinality product fields. Keep narratives out. | Genuinely rare response delays. Only forwarded, published complaints are represented. Require adequate independent positive cases across companies and restrict to administrative categories. |
| [Service desk tickets](https://archive.ics.uci.edu/dataset/498/incident+management+process+enriched+event+log) | Test whether event histories can be reduced to valid ticket snapshots. | One example at first assignment. Retain the final closure and reopening record only for labels. |
| [Great Britain MOT](https://www.data.gov.uk/dataset/e3939ef8-30c7-4ca8-9c7c-ad9475cc9b2f/anonymised_mot_tests_and_results) | Test a known inspection outcome using ordinary mixed pre-test fields. | Use a single ordinary test per vehicle. Keep age, odometer and coarse make or model before the result. Drop retests, identifiers and failure reasons. Check grouping and vehicle lineage, including any external vehicle dataset aliases. |
| [Dota2 Games Results](https://archive.ics.uci.edu/dataset/367/dota2+games+results) | Include a large, less imbalanced binary control. | Balanced-task control candidate with pre-game picks only. Keep the official test partition sealed. Drop cluster, group identical lineups and team reversals. The two-hour collection limits transfer. |
| [Covertype](https://archive.ics.uci.edu/dataset/31/covertype) | Include a multiclass numeric and indicator control with geographic dependence. | Multiclass control. Keep wilderness areas intact, exclude the area indicator, and never randomly split adjacent cells. Four areas limit uncertainty estimates. |
| [Borg 2011](https://github.com/google/cluster-data/blob/master/ClusterData2011_2.md) | Test early resource fields against rare operational interruptions. Group attempts. | Large infrastructure event stream. Retain one first schedule per job and require several independent time blocks. |
| [US trademark case files](https://www.uspto.gov/ip-policy/economic-research/research-datasets/trademark-case-files-dataset) | Test an administrative event with documented filing and opposition times. | Use the cataloged 1870–2023 administrative release, including a consistent modern cohort. The main page also lists a later edition. Check that the event table covers negative cases. |
| [Global coral bleaching](https://www.bco-dmo.org/dataset/773466) | Test a natural field observation with explicit zeros and mixed survey conditions. | Require surveyed negatives and a protocol identifier available before outcome collection. Exclude target-derived bleaching indices. |
| [French sports facilities](https://www.data.gouv.fr/datasets/recensement-des-equipements-sportifs-espaces-et-sites-de-pratiques-2) | Check a separate multiclass registry and exclude identity shortcuts. | A national inventory of operating venues. Require explicit public, club and business categories. Verify these fields are observed and sufficiently distinct from the label. |
| [Rail equipment accidents](https://catalog.data.gov/dataset/rail-equipment-accident-incident-data-form-54) | Check multiple event types and compatible pre-event fields. | Use coarse pre-incident data only. Require equipment type and operator inputs to predate determination of outcome. |
| [Madrid premises census](https://datos.gob.es/es/catalogo/l01280796-censo-de-locales-sus-actividades-y-terrazas-de-hosteleria-y-restauracion-historico) | Test a repeated census with mixed categorical variables and a missing-record trap. | Check stable location keys, establishment turnover and cadence of the underlying census. Exclude premises that disappear without a final status. |

### Source groups by domain

Each potential origin contributes one group even if multiple years, targets or releases are available. The broad domains group related tasks for coverage accounting. The group keys are bookkeeping labels. We sometimes group records more broadly than their publisher. For example, we count the Canadian and US patent tasks once because one invention can lead to filings in both countries. We also count US and Australian trademark collections once pending a check for shared marks. City data and related data on mobility, permits or procurement share some conservative groups even across jurisdictions. This makes the reported group count a planning estimate. Independent events, dates and entities still require verification.

| Domain | Training | Reserve |
|---|---:|---:|
| Marketplaces and commerce | 11 | 2 |
| Education and libraries | 2 | 2 |
| Equipment and networks | 4 | 2 |
| Media and games | 5 | 2 |
| Public services | 8 | 6 |
| Property and planning | 4 | 3 |
| Transport and logistics | 7 | 2 |
| Records and oversight | 7 | 1 |
| Environment and utilities | 10 | 5 |
| Agriculture and ecology | 5 | 5 |

### Is that enough?

The planning floor is 40 training and 20 reserve groups after screening. Here is how much source attrition would matter if each group independently survived the next screen at a common hypothetical rate. The table uses binomial probabilities. In practice, related licenses and domains may fail together, making this too optimistic.

| Illustrative survival | Expected training groups | Expected reserve groups | Chance of ≥40 training | Chance of ≥20 reserve |
|---:|---:|---:|---:|---:|
| 50% | 31.5 | 15.0 | 2.15% | 4.94% |
| 70% | 44.1 | 21.0 | 89.54% | 73.04% |
| 80% | 50.4 | 24.0 | 99.93% | 97.44% |
| 90% | 56.7 | 27.0 | 100.00% | 99.99% |

At 30 independent reserve groups and no ties, at least **21 wins** would be needed for an unadjusted two-sided exact sign test at 5%. It would take more evidence for multiple comparisons or domain-level dependence. A sign test does not measure the size of the gain.

For a paired mean difference, use a rough normal approximation of 2.8 × the standard deviation of the paired differences divided by the square root of the group count. This approximates 80% power at a two-sided 5% level. The examples below illustrate sensitivity to variation. The assumed deviations are hypothetical. Use a prespecified paired analysis and multiple independent training streams for the actual decision.

| Assumed SD of paired Skill differences | Rough detectable gain, 30 groups | Rough detectable gain, 29 groups |
|---:|---:|---:|
| 0.010 | 0.0051 | 0.0052 |
| 0.020 | 0.0102 | 0.0104 |
| 0.050 | 0.0256 | 0.0260 |

## How to qualify a source

1. Confirm the publisher, upstream origin, version, permitted uses and independent sampling unit. Require an admissible source record before acquisition. Keep derived targets, original labels and censoring rules explicit.
2. Check identity against the development set, external panels, protected lists and the full TALENT catalog. The current metadata screen covers 483 records including repeats. It screens names, listed aliases, URLs and recorded IDs, plus exactly matched row counts where available. Aliases, transforms, joins, shared organizations and subsamples can still hide overlap.
3. Before any future experiment, require independently approved overlap checks on schemas, entities, transformed rows and columns. Keep protected tests sealed. Quarantine uncertainty. A source must never enter both the candidate training pool and the reserve, even under a different label.
4. Choose a prediction time, then reconstruct a genuine earlier snapshot. Test a baseline with names, entity IDs, timestamps and target-derived fields removed. Reject a source if the outcome is mechanically recoverable, the historical snapshot cannot be reconstructed, or missing outcomes are confounded with negatives. Explicitly record denominators and exclusions.
5. Tabulate observations, independent events, unique entities, source groups, class proportions, categorical features and cardinality, missingness, natural positives per validation block and context lengths. Report separate counts of sources above 10,000 independent observations. Avoid counting repeated events as new evidence.
6. Keep the reserve sealed. Compare continuations inside the training pool as described in the Stage 4 experiment plan. Decide on a single candidate before the independent confirmation. Keep Stage C if transfer is ambiguous or if any quality or cost safeguard fails.

The proposed targets and controls below are experimental designs. A link identifies the underlying collection and the terms listed at screening time. The accompanying CSV retains unresolved entries, source keys, exact exclusion classes, license links and the full working notes.

## Investigate for training

- [Markets, education, equipment and media](sources/training-a.md)
- [Public services, property and planning](sources/training-b.md)
- [Transport, records and oversight](sources/training-c.md)
- [Environment and agriculture](sources/training-d.md)

## Keep aside for independent confirmation

- [Markets, education, equipment, media and public services](sources/reserve-a.md)
- [Property, transport, records, environment and agriculture](sources/reserve-b.md)

## Known overlaps

- [Pen-Based Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/81/pen+based+recognition+of+handwritten+digits) · catalog, protected benchmark.
- [Polish Companies Bankruptcy](https://archive.ics.uci.edu/dataset/365/polish+companies+bankruptcy+data) · development.
- [HTRU2](https://archive.ics.uci.edu/dataset/372/htru2) · catalog, external.
- [Online Shoppers Purchasing Intention](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) · catalog, development.
- [Accelerometer Gyro Mobile Phone](https://archive.ics.uci.edu/dataset/755/accelerometer+gyro+mobile+phone+dataset) · catalog.
- [Accelerometer](https://archive.ics.uci.edu/dataset/846/accelerometer) · catalog.
- [Garment production](https://archive.ics.uci.edu/dataset/597/productivity) · catalog, external.
- [Sports article objectivity](https://archive.ics.uci.edu/dataset/450/sports+articles+for+objectivity+analysis) · catalog.

## Source metadata

The CSV files preserve the original order of all 210 entries, including the holds and exclusions. Each file repeats the header. Read them in filename order and skip the header after the first file. All candidates still require a separate eligibility and overlap review.

- [Entries 1–15](metadata/001-015.csv)
- [Entries 16–30](metadata/016-030.csv)
- [Entries 31–45](metadata/031-045.csv)
- [Entries 46–60](metadata/046-060.csv)
- [Entries 61–75](metadata/061-075.csv)
- [Entries 76–90](metadata/076-090.csv)
- [Entries 91–105](metadata/091-105.csv)
- [Entries 106–120](metadata/106-120.csv)
- [Entries 121–135](metadata/121-135.csv)
- [Entries 136–150](metadata/136-150.csv)
- [Entries 151–165](metadata/151-165.csv)
- [Entries 166–180](metadata/166-180.csv)
- [Entries 181–195](metadata/181-195.csv)
- [Entries 196–210](metadata/196-210.csv)
