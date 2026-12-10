# Issue 31: small CPU learner, one task at a time

Current decision: the user accepted the TabICLv2-derived defaults on 2026-12-10.
See [the accepted contract](../specs/0031-learner.md). The research statuses below
are retained as historical evidence, not the current implementation decision.

Visual decision aid: [architecture picture gallery](0031-architecture-gallery.md).

Issue: [#31](https://github.com/Avistian/r0/issues/31).
Baseline: `7575b74525d1594ebed8d7261c0daf139cfb5617`.
First task: dependency and public-contract audit. No architecture is selected and
no learner is implemented by this document. Architecture and supported limits
remain open, as required by the issue.

## Task 1: baseline audit — complete

Both prerequisite issues, #21 and #22, are CLOSED on GitHub. Current source has:

| Boundary | Available behavior | Consequence for #31 |
| --- | --- | --- |
| `r0.modules.episodes.Episode.predictor_view()` | Produces an immutable `PredictorView` containing typed features, context rows/targets, query rows, declared classes and class provenance. It omits query targets and task/source identities. | Use the inference view at the public prediction boundary; keep whole episodes and generator mechanisms outside forward inputs. This boundary alone does not prove a future model is leak-free. |
| `Feature`, `Row` and `PredictorView` | Six kinds: continuous, count, binary, categorical, ordinal and timestamp. Missing values use `None`; float NaN/Inf are rejected. Ordinals have declared order; timestamps declare UTC epoch units. | Define representations for every kind, distinguish missing/unknown/padding, and apply masks before numeric arithmetic. |
| Episode class schema | Explicit string class vocabulary and provenance, with targets validated against it. Binary requires two classes; multiclass at least three. | Preserve declared classes even when absent from context. Choose the learner's own maximum explicitly. |
| Episode shapes | Nonempty context/query/features; disjoint original row IDs. Rows are immutable tuples, without tensor batching or padding fields. | Batching, padding masks, feature masks and CPU caps need a learner adapter contract; they cannot be assumed to exist already. |
| `r0.modules.oracles` | Beta–Bernoulli/Dirichlet classification and linear/RBF GP references consume `PredictorView` plus explicit oracle assumptions. Predictions expose class order/probabilities or means and variance/covariance diagnostics. | Reuse saved fixtures for inspectable calculations. Oracle assumptions and posterior internals are audit truth, not learner inputs. The oracle's 16-class cap does not select a learner cap. |
| `r0.modules.model` | Empty entry point; its sole test checks importability. | There is no existing trainable reference model or forward contract to extend. |
| Comparison baselines | Private comparison code implements context-fitted transformations and explicit `learner_fixture` substitutes. | These are baselines/fixtures, not #31 delivery. Respect module boundaries; do not import private comparison preprocessing into the model. |

Source pointers: [episodes](../../src/r0/modules/episodes/__init__.py),
[oracles](../../src/r0/modules/oracles/__init__.py),
[oracle worked fixtures](../../tests/fixtures/oracles/README.md),
[model](../../src/r0/modules/model/__init__.py), and
[module boundaries](../../src/r0/modules/README.md).

The existing [Curie transfer review](../reconciliation/curie.md) identifies
attention, normalization and feed-forward components at pinned source
`331e6108a97c89e3144d8d482f9c49ea113144da`. This task read that review, not the
pinned implementation. Source inspection remains required before new model code.
Its text-position assumptions do not establish tabular permutation behavior;
the repository's no-copy rule remains binding.

Verification on the baseline, using the existing environment without syncing:

```sh
UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python3 scripts/run_check.py pytest tests/episodes tests/oracles tests/model -q
```

Result: 14 tests passed, exit 0. This verifies existing prerequisites, not learner
correctness or learned context use. No source code, dependencies, cloud jobs or
training were changed/run in this task.

## Next bounded tasks

Complete and report one task before moving to the next. Every PR targets `main`.

1. **Architecture decision brief:** inspect pinned Curie source and relevant primary
   architecture sources; propose one tiny design with tensor shapes and CPU cost.
   Compare row versus cell tokens, head sharing, point versus distributional
   regression, class representations, numeric/missing encodings and query masking.
   Present concrete limits and tradeoffs for agreement before model implementation.
2. **Public input/output contract:** implement the agreed prediction/config boundary,
   declared class decoding and explicit shape/cap errors; add isolation fixtures.
3. **Context-only preprocessing:** handle typed values, missing/unknown/constant
   columns, padding and extreme finite values under the agreed numerical policy.
4. **Context conditioning and task heads:** implement one agreed design in small
   increments, with context permutation and independent-query/chunking checks.
5. **Inspection and compatibility:** expand L31-01–L31-08 into individually checkable
   option records, exercise the broad #27–#30 regimes, retain failures, and publish
   fixed-parameter regression/binary/multiclass walkthroughs with independent math.
6. **Teaching delivery:** whole-model diagram, exercises/answers, saved forward
   artifacts, local/Colab notebook and measured CPU profile. Mark unrun environments
   honestly. Optimization/checkpoint training stays #32; comparisons stay #35/#36.

This sequence does not narrow the issue's required variety. The full issue remains
OPEN; option coverage, architecture agreement and every learner implementation
step are PENDING. Forward compatibility will not establish predictive quality.

## Task 2: research in progress — implementation withheld

On 2026-12-04 the user chose “Keep researching; don't implement yet”, then
preferred a recent-paper architecture such as TabICLv2. No architecture approval
or implementation authorization is inferred from that preference.

- [Modern architecture brief](0031-modern-architecture.md): current research
  direction, stage-preserving CPU profiles and explicit adaptations.
- [Earlier row-only candidate](0031-reference-design.md): retained comparison,
  not selected.
- [Primary architecture sources](../research/0031-reference-architecture-sources.md):
  model-specific alternatives and actual pinned Curie inspection. This subsequent
  task closes the earlier source-reading gap, not an implementation acceptance gate.
- [Released-source isolation audit](../research/0031-query-isolation-source-audit.md):
  pinned masks, preprocessing fallbacks, optional transductive paths and caches.
- [Typed numerical contracts](../research/0031-typed-numerical-contracts.md):
  representation choices and concrete overflow, precision and output counterexamples.

Research documents distinguish inspected code, source descriptions, derived
consequences and unexecuted checks. No learned-quality claim follows from them.

Additional bounded research passes:

- [TabICLv2 output contracts](../research/0031-tabicl2-output-contracts.md):
  declared-class mismatch, early radix versus late hierarchy, quantile grids,
  reconstructed moments and version-scoped original-unit behavior.
- [Newer Kumo encoder source](../research/0031-kumo-encoder-source.md):
  typed periodic inputs, missing flags, repeated encoder stages and scaling.
- [38-option research ledger](../research/0031-option-ledger.csv): separate stable
  records for architecture/representation/head/flow alternatives. All implementation
  statuses remain PENDING; no configuration distributions or numeric support are
  silently selected. This is the initial design ledger, not the full generator
  compatibility or teaching acceptance inventory.

The requested [Lattice and Seldon follow-up](../research/0031-lattice-seldon.md)
adds current primary-source and released-code evidence. Lattice contributes
separate ECDF rank, attention-output gate and residual-depth alternatives; the
November Seldon family is distinguished from the earlier report and Seldon+ API.
Architecture selection remains PENDING; these sources do not authorize implementation.
