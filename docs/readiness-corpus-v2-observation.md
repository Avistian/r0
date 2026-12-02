# Observed finite-corpus readiness distributions

The explicit [v2 corpus](finite-readiness-corpus.md) produced **1,000 saved tasks and
1,000 offline reports**, with zero failed or pending requests and zero foundation
training consumption. All 252 authored configuration shapes passed preflight, and
all 50 gallery IDs chosen before generation produced two-dimensional context
plots. These are execution/report denominators, not native-generator or paper
acceptance claims.

## Observed metrics

Each task used 128 context rows for fitting and 64 different context rows for
scoring. Its 64 query rows were not used. Values below are medians, with 10th–90th
percentiles in parentheses; per-family/type/regime/shape tables retain finer
coverage. Regression R² and classification AUROC are not comparable scales.

| Task / metric | Defined per learner | Linear model | LightGBM |
| --- | ---: | ---: | ---: |
| Regression / R² | 334 / 334 | 0.207 (−0.163–0.927) | 0.384 (−0.071–0.820) |
| Binary / AUROC | 333 / 333 | 0.656 (0.465–0.871) | 0.647 (0.489–0.872) |
| Multiclass / macro OVR AUROC | 331 / 333 | 0.646 (0.494–0.856) | 0.663 (0.508–0.854) |

Two multiclass holdouts lacked a declared class. Their AUROC is undefined for
both learners and remains in the denominator. No negative score, weak task or
failure was filtered out. No readiness threshold or production mixture was chosen.
The declared lower/higher-noise regimes describe configuration, not measured
hardness labels.

The 32-feature GP strata illustrate why aggregate medians are insufficient:
LightGBM median R² was −0.078 in the lower-noise stratum (7 tasks) and −0.204 in the
higher-noise stratum (8 tasks). Binary median AUROC was 0.465/0.506 respectively
(8 tasks each). This is weak predictive evidence at the tested context budget,
not proof that the GP implementation is incorrect or universally unlearnable.
The [controlled XOR/noise study](https://github.com/Avistian/r0/pull/163) provides a
separate learner-capacity check; neither experiment establishes downstream
foundation-model benefit.

## Retained request and stratum records

[Summary](examples/readiness-corpus-v2/summary.json),
[metric distributions](examples/readiness-corpus-v2/metric-distributions.json),
[baseline parameters](examples/readiness-corpus-v2/baseline-parameters.json),
[environment](examples/readiness-corpus-v2/environment.json),
[hash bindings](examples/readiness-corpus-v2/bindings.json) and
[preflight observation](examples/readiness-corpus-v2/preflight-observation.json)
retain the measured settings and qualifications.

| Family | Requests | Per-request design | Task/regime/shape denominators and metrics |
| --- | ---: | --- | --- |
| Linear | 144 | [CSV](examples/readiness-corpus-v2/linear-requests.csv) | [CSV](examples/readiness-corpus-v2/linear-strata.csv) |
| Polynomial | 144 | [CSV](examples/readiness-corpus-v2/polynomial-requests.csv) | [CSV](examples/readiness-corpus-v2/polynomial-strata.csv) |
| GP | 144 | [CSV](examples/readiness-corpus-v2/gp-requests.csv) | [CSV](examples/readiness-corpus-v2/gp-strata.csv) |
| Network | 144 | [CSV](examples/readiness-corpus-v2/network-requests.csv) | [CSV](examples/readiness-corpus-v2/network-strata.csv) |
| Direct | 142 | [CSV](examples/readiness-corpus-v2/direct-requests.csv) | [CSV](examples/readiness-corpus-v2/direct-strata.csv) |
| Oblivious | 141 | [CSV](examples/readiness-corpus-v2/oblivious-requests.csv) | [CSV](examples/readiness-corpus-v2/oblivious-strata.csv) |
| Fitted | 141 | [CSV](examples/readiness-corpus-v2/fitted-requests.csv) | [CSV](examples/readiness-corpus-v2/fitted-strata.csv) |

The design contains 371/315/314 tasks with 2/8/32 features, and 504/496 lower/higher
noise requests. Tree depth and network width are only applicable to their named
families. Missingness was measured as zero in every task. The recipes use numeric
features, but saved feature schemas are undeclared: the reporter correctly records
categorical share as unknown, not as a measured zero. Class-balance distributions
include all 666 classification tasks; regression is not assigned a class-balance
value. These numeric-only regimes do not cover observation transformations.

The core checkout was `f07e7bfd5b8e23e7a6268233033ef8e9359536dd`; the retained driver
content hashes identify the executed authoring snapshot. Its published driver is
in PR #172. The corpus/readiness commands reconstruct full task archives, context
folds, original-unit predictions or class probabilities, exact source identities
and the 50-slot gallery. Compact tables here are projections, not replacements
for those raw packets. Browser rendering was not separately verified.

## Historical rejection and limits

[The rejected first design](examples/readiness-corpus-v2/rejected-v1.json) retains
pilot 240/252 and v1 953/1,000 saved counts, the 47 failed IDs and exact error
classification. Vector direct leaves were incorrectly requested under a scalar
source profile; the generator's refusal was correct. Version two explicitly uses
`r0-extension-v1`. These are corrected authoring runs, not 2,252 independent
accepted samples, and the historical rejection was not erased.

Generation and baseline timings were recorded on a shared host running concurrent
repository tests. They are not uncontended throughput or comparisons with GPU
training steps. Native generator correctness remains NOT_ASSESSED by this report;
source equivalence is NOT_VERIFIED; downstream benefit is NOT_MEASURED. No task
filter, paid run or foundation-model training was performed.
