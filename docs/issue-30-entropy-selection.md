# Explicit entropy-ranked variable selection

`OP.selection.03` is now implemented through `EntropySelectionPlan` and the existing
`select_diverse_columns`, `select_diverse_observations` and
`select_diverse_network_observations` public interfaces. It has a distinct
`knn-entropy-selector-r0-v1` plan and retained `EntropySelection` record. Existing
k-means/farthest-point plan fields and serialized bytes are unchanged.

[O’Prior §2.1](https://arxiv.org/html/2605.18971v1#S2.SS1) names nearest-neighbour
entropy ranking, but does not specify the neighbour count, normalization, ties or
handling of duplicate values. This implementation supplies an explicitly named r0
adaptation. It does not claim recovered source defaults or the whole O’Prior task
mixture. Community selectors remain separate required work.

## Exact numerical and selection contract

Each continuous candidate channel supplies one scalar sample per independently
generated calibration row. With `n` rows and explicit `k=neighbors`, exclude a
sample's own diagonal, find its kth absolute scalar distance `r`, and estimate

```text
entropy = psi(n) - psi(k) + log(2) + mean(log(r))
```

The integer digamma difference is evaluated as a finite harmonic sum. Candidates
rank by descending entropy, with exact ties broken by original candidate index.
The selected target slots precede feature slots, following the existing explicit
r0 role convention. Raw scaling is default; optional population-standardization
uses only the independent calibration population and replaces zero standard
deviation by one. This changes what differential entropy measures, so scaling is
part of the retained plan rather than an implicit preprocessing choice.

If any kth radius is zero, the continuous entropy estimate is undefined. Retain
`None` and the exact zero-radius count, rank that candidate after finite estimates,
and break ties by index. Constant and repeated columns remain selectable when
needed; no jitter, clipping, retry, or deletion of valid weak tasks occurs.
Nonfinite arithmetic rejects. Native categorical codes reject because their code
spacing does not define continuous differential entropy.

Calibration is independent of episode context/query rows and query labels. The
complete source, calibration, seed, entropy scores, degeneracy counts and selected
indices are retained. Strict decoding recomputes them and rejects altered scores.
Generation consumes the frozen choice. Existing paired task changes preserve it.
The deterministic ranking consumes no random draws beyond the separately keyed
source calibration; its seed remains part of that enclosing identity.

Bounds precede calibration and distance allocation: at most 1,024 rows/candidates,
262,144 calibration cells and 16,777,216 scalar distance cells across candidates.
Only one candidate's distance matrix is processed at a time. The enclosing causal
working-memory estimate reserves both distance temporaries; this is admission
accounting, not a measured operating-system RSS guarantee.

## Runnable delivery and retained evidence

```sh
r0 generate --config configs/generation/entropy-observations-cpu.json --out entropy-tasks
r0 generate --config configs/generation/entropy-observations-cpu.json --out entropy-tasks
python scripts/run_check.py python scripts/entropy_selection_walkthrough.py --out /tmp/entropy-proof
```

The retained [report](examples/entropy-selection/report.json) records two actual
constructed tasks, scalar sorted-distance/SciPy-digamma oracle scores, saved/online
identity and zero-new-task resume. No task was acknowledged as trained. The
[manifest](examples/entropy-selection/manifest.json) identifies production feature
files and walkthrough. The final receipt was executed after strict selector-object
validation was finalized.

Tests first failed at the missing public plan, then at frozen-envelope admission,
and finally at CLI construction. Passing checks include the literal unit-spaced
four-point entropy `11/6 + log(2)`, scaling by two adding `log(2)`, constant-column
retention, ties, wrong k, native-category refusal, nonfinite arithmetic, tampered
scores and query-count invariance. Source-paper parameter distributions remain
undisclosed; model usefulness and broad production throughput are not established
by this component.
