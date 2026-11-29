# Diversity-aware variable selection

Inventory options **M2.selection.01** (k-means) and **M2.selection.02**
(farthest-point) are now available through `DiversitySelectionPlan`,
`select_diverse_observations`, and the existing network observation API's new
`select_diverse_network_observations` entry point. Existing random/window
requests, raw draws and serialized recipes remain unchanged.

[Mitra-v2 section 2.3](https://arxiv.org/html/2609.04540v1#S2.SS3) names k-means,
farthest-point and random strategies for selecting features and targets from
concatenated node outputs. It does not specify the distance, scaling, initialization,
tie handling, empty-cluster law or calibration procedure. The settings below are
explicit **r0 adaptations**, not recovered source defaults or checkpoint reproduction.

- Candidates are continuous-valued channel vectors over an independent fixed
  synthetic calibration population. The calibration seed and source identity are
  retained. Episode query rows/labels and episode context statistics never fit
  the selector. The calibration mode is `independent-synthetic-fixed`.
- Distance is squared Euclidean; scaling is raw or per-channel z-score over that
  calibration population. Zero standard deviation uses scale one. Nonfinite
  arithmetic rejects visibly; it is never clipped or retried.
- Initialization is lowest-first farthest traversal, seeded-first farthest
  traversal, or seeded distinct candidates. For farthest-point selection, the
  first initialized candidate anchors the traversal; each subsequent choice
  maximizes distance to the nearest already selected candidate.
- K-means uses bounded Lloyd iterations with a declared maximum, exact unchanged-
  center termination and retained centers. Empty clusters keep their prior center.
  Nearest unused original candidates represent centers in center order.
- All exact ties choose the lowest original candidate index. Select the total
  number of target and feature channels jointly without duplicates: target slots
  first, remaining slots features. This role ordering is an r0 choice, not a
  disclosed Mitra ordering. Targets and features cannot overlap.

The network convenience selects from the existing propagated-block catalog and
retains the complete source request. The generic API accepts numeric functional
graphs and explicit candidate references. Native categorical codes are rejected
at the distance-selector boundary; there is no implicit ordinal metric. Continuous
representations or separately declared post-selection categorization use their
existing contracts. Native categorical graph selection is not claimed here.

Saved generation consumes frozen selected channels. Decoding and paired-envelope
validation replay deterministic calibration/selection arithmetic to check custody;
they do not fit a source tree/backend or replace retained choices. A changed task
noise level leaves calibration and selected channels fixed. Changing feature/output
counts requires a new explicit selection. Numerical traces expose settings,
selection indices, roles and calibration mode.

Both selectors have guarded CLI examples:

```sh
r0 generate --config configs/generation/kmeans-observations-cpu.json --out /tmp/kmeans-tasks
r0 generate --config configs/generation/farthest-point-observations-cpu.json --out /tmp/farthest-tasks
```

Repeating a command verifies saved requests and resumes without replacing archives.
Tests include hand-computed four-point geometry, duplicate/constant columns, empty
clusters, distinct role indices, query-count invariance, coherent calibration
tampering, public paired recipes, archive reopening, inspection and CLI resume.
At most 1,024 candidates/1,024 calibration rows and explicit cell/work bounds are
admitted in addition to source limits. This is no claim of full Mitra Hybrid SCM
composition, native-category distance support, full paper coverage, measured
transfer benefit or 100M-throughput qualification.
