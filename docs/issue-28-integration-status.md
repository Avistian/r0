# Issue 28 integration status

Latest full-check PASS: `6cdd80676a08dc7ae796b2f7983ee51b79b9ae19`,
**6,697 passed, 1 skipped, 2 warnings**, `make check` exit 0, 7,136.58
pytest seconds. This verifies that checkpoint, not current HEAD.
`e9c41bd` previously passed 6,396 tests (9,104.21 pytest seconds).
Earlier passes: `33938e1` passed 6,308 tests in 8,857.61 pytest seconds;
`504f0a1` passed 6,093 tests in 6,461.53 pytest seconds.

Full checks at `16ef68b` and hosted `3333740` failed. Three stale explorer
assertions were repaired by `7fa254c`; the hosted floating-point row-reference
assertion was revised in `e9c41bd` with exact draw/full-batch checks and a bounded
row-arithmetic tolerance. Original failures retained. Hosted `46195047214` (`7cb6a73`) and `46206283473` (`c2d704f`) passed; PR #125 checks `42ae1d0`.
The newer `55dfbde` full check failed Markdown example formatting;
The corrected `1f87cb4` check passed; newer immutable checks are running.
**Issue #28 remains incomplete; current-head full verification is pending.**

Recent generator delivery now includes:

- Actual-row numerical and typed graph fitting, all seven categorical converters,
  continued graph passes, and the explicit one-warm-up dataset lifecycle. See
  [typed batches](issue-28-typed-batch-graph.md),
  [continuation](issue-28-batch-continuation.md) and
  [warm-up datasets](issue-28-warmup-datasets.md).
- Actual-population XGBoost parameter sampling and TabICL architecture composition;
  see [retained parameter laws](issue-28-population-xgboost-parameters.md).
- Dirichlet class-frequency fitting, saved regression-to-classification adapters,
  fresh source construction and V6 campaign allocation. See
  [class frequencies](issue-28-class-frequencies.md). This does not reproduce an
  undisclosed upstream coupling or replace native categorical mechanisms.
- V5's 48 added actual-row campaign cells have a measured 96-dataset local pilot;
  see [scope and measurements](issue-30-batch-campaign.md). V6's additional 128
  class-frequency cells now have a [256-task pilot and audits](issue-30-frequency-campaign.md).
  This does not qualify the complete mixture or 100M generation.

Remaining scope includes every unimplemented inventory option, broader #29/#30
source/observation/mixture combinations, diversity and resource qualification,
current-source full checks, and hosted Colab persistence evidence. A 100M quota
plan is available; sustained generation of 100M independent datasets is not proven.
Preset counts are not method-coverage percentages.

Earlier complete-source checkpoint `1b69b350` passed 5,517 tests, one skip and one
warning in 3,926.96 pytest seconds. It and the older results below remain historical.

The user moved all UI/explorer obligations from #28/#29/#30 to #126. Generator
completion now prioritizes headless create/save/reload/replay; older UI completion
clauses below are historical. Recent changes add a direct `r0 generate` command,
structural topology composition and retained typed intervention policies. The
[Sampled GP policies](issue-28-gp-sampled-policies.md) await full verification.
The earlier `bdceb5a` checkpoint passed 3,778 tests and is retained in the
[typed/convolution checkpoint](issue-28-typed-convolution-checkpoint.md).


The accepted scope remains [the full specification](specs/0028-causal-network-generators.md),
including every in-scope option in the recorded paper inventory. This checkpoint
is incomplete. Scoped reviews below establish only the listed behavior. They do not establish
scientific acceptance or whole-issue completion.

## Previous generator-family source check

Source `6c0cd82d1456ff15c7109247814e2d99c023ae60` passed full `make check`:
3,600 passed, one skipped, one warning in 1,836.22 seconds; all static gates passed.
The [generator-family checkpoint](issue-28-generator-families-checkpoint.md)
records the precise inclusion boundary. Later typed policies, population envelopes
and convolution workbench changes have separate scoped evidence and are not
covered by that earlier full run. The observation checkpoint below is retained as history.

## Previous observation publication checkpoint

Source `3e7e17d9a7b0e991afba3a5d5b575a9d8f3d584d` passed full `make check`:
3,516 passed, one skipped, one warning in 1,743.43 seconds; all static gates passed.
This adds retained XGBoost fitting/graph/workbench paths, batch prototype populations,
repaired stochastic-target traces, source-qualified observation envelopes and
causal reference curves. The general-architecture observation profile is included
as a library interface. Its additional workbench presets, broader convolution and
recursive-forest graph integration, and sampled intervention policies are later
candidates, outside this exact-source full-suite result.

The [observation checkpoint](issue-28-observation-checkpoint.md) records included
behavior, scoped numerical/browser evidence and remaining work. Full paper and
beyond-paper variety, lifecycle combinations, complete local/Colab delivery and
resource/scientific qualification remain required. This is not whole #28 acceptance.

## Previous source-root and prototype publication checkpoint

Source `dd52a7a70cf38d8cd95e717f9f15bd2ca805c89d` passed full `make check`:
2,908 passed, one skipped, one warning in 1,696.40 seconds; all static gates passed.
This adds repaired source-root/profile custody, frozen prototype banks, root-stage
interventions and guarded local workflows. The [prototype checkpoint](issue-28-prototype-checkpoint.md)
records scoped independent arithmetic/browser evidence and preserved failures.
At that revision, batch-dependent prototypes, broader paper/beyond-paper options,
XGBoost and other backend/lifecycle candidates, hosted/resource qualification and
standalone stochastic-target trace dependencies remained outstanding.

## Previous neural-noise publication checkpoint

Source `ceb5e4f66666fe90526640bd97c320d17ea95a5e` passed full `make check`:
2,554 passed, one skipped, one warning in 1,455.55 seconds; all static gates passed.
This adds independently reviewed sampled neural hyperpriors, internal neural noise
and guarded local workbench delivery across seven architectures. See the
[neural-noise checkpoint](issue-28-neural-noise-checkpoint.md) for source semantics,
actual browser/numerical evidence and preserved rejection history. Source-root and
prototype integration, XGBoost, wider paper coverage and hosted/resource evidence
remain separate open work. No whole-issue acceptance is implied.

Earlier network-view publication and retained environment-integrity failure history
are preserved in [the historical checkpoint ledger](issue-28-integration-history.md).

## Combined checkpoint scoped evidence

Scoped evidence for predecessor `01a4a4c` (2,162 tests, one skip/warning):

- Explorer: root-authored Chromium checks cover RF majority construction, large
  integer identities, two Next-task operations without changing frozen fit data,
  replay, repeated row inspection, weighted-parent editing, save/reopen/download,
  ZIP integrity and mobile rendering. No hosted execution claim.
- Kumo products: independent reviews cover the two-child source variant, seven
  child families, shared inputs, calibration ownership, mixed source selections,
  corruption rejection and unchanged pure-catalog records.
- Interventions: the original `27f2683` accepted contradictory task-type metadata.
  Repair `69fb169` rejects both-side semantic metadata mutations, including old
  invalid saved archives, while preserving valid archives and descriptive historical
  environment records. Independent review reran 77 numerical cases. Root integration
  adds nine literal Kumo-product cases and eight fitted-archive custody cases.
- Asymmetric priors: independent review of `91ef9f5` covers all 14 files, 18 raw
  Gamma/normalization configurations, eight mixed-kind seeds, malformed/tampered
  records, six atomic failures and 27 byte-identical legacy configurations.
  These weights are logit offsets, not guaranteed emitted category frequencies.

The first explorer test attempt overlapped a root cherry-pick and is INVALID
verification because subprocesses read temporary conflict markers. Its failure
is retained separately. The corrected frozen integration run passed 75 focused
checks before the final metadata/asymmetric cherry-picks. Evidence remains ignored; follow-on candidates are qualified below.

## Retained construction checkpoints

The [historical construction ledger](issue-28-construction-checkpoints.md) retains
every earlier source hash, result, rejection and qualification.

## Parent, fitted-tree and sampled-native follow-on review

These integrations were included in the earlier 2,050-test checkpoint. Scoped
independent reviews establish only the behavior described below.

- Parent composition `8097c3b` passed bounded independent review of all 22 changed
  files, 84 multioutput arithmetic cases, six raw-custody/archive cases and 14
  reconstructed ancestor/slice/reducer calibration populations. Geometry/native
  integration `365a9a5` subsequently passed independent review of all 27 files,
  30 native fit populations, mutation/rollback probes and nine legacy hashes.
  Parent-specific UI delivery remains separate follow-on work.
- Sampled-native UI `7b625ce` was rejected because malformed row geometry failed
  before the attempt receipt. Repair `575d347` moved task decoding inside the
  guarded worker. Independent reruns checked invalid row count, context count and
  empty observations: each retains the original controls in a failed receipt and
  preserves the entire active view. Subsequent independent browser/public review
  passed typed construction, threshold arithmetic, inspection, frozen edits,
  save/reopen/export and mobile layout. Hosted Colab remains NOT_RUN.
- Fitted trees `e0fdd72` were rejected for nonfinite boosted class scores reaching
  argmax. Repair `ddf1c5b` rejects those scores. Independent checks exercised both
  public inference interfaces for identity/sigmoid/softmax boosting and preserved
  a finite `1e308` leaf. Further review then found contradictory learning-rate
  plan/backend/output metadata. Repair `2122622` binds declared backend settings,
  observed classes, boosted learning rates and depth bounds. Independent repair
  probes rejected 52 metadata/class-map mutations; remaining independent fitted
  review passed 12 family/task configurations, ancestry, raw replay and budgets.
- Authored fitted-tree parent and joint membership `75ebb93` has ten public
  regressions that failed before implementation; 69 combined focused checks and
  commit hooks passed afterward. This does not extend the sampled eight-family
  parent selector to fit trees automatically.

Original failed probes, subsequent checks and browser artifacts remain local,
ignored evidence. None of these scoped reviews establishes complete #28 coverage.

Original rejection probes and failure logs are retained alongside repairs. Local
copies live under ignored `docs/evidence/issue-28-parallel/`, with a byte-verified
`manifest.json`. This directory contains both independent probes and separately
identified author/full-suite reports. It is local retention, not portable public
artifact delivery. The terminal `a22eb63` full-check log is included; later worker candidates are
not covered by that result.

## Published combined verification

Exact source `606aa5ec922f9fd42c5a13da0b37b81b5f8e74e8` passes full `make check`:
**1,852 passed, one skipped**, pytest-reported 689.98 seconds, all static gates.
The detached runner retained exit code zero in
`/tmp/r0-28-publication-integration/docs/evidence/issue-28-publication/`:
`detached-check-receipt.json`, `detached-make-check.log` and
`run_check_retained.py`. Reproduce repository verification with `make check` in
the existing environment. Generated artifacts remain ignored.

The earlier tool-managed check at `5330c88` also terminated with exit143 before
its summary; both interrupted runs remain incomplete, not retroactively passed.
Numerical pipeline and native explorer successors have separate scoped reviews;
they are not included in this 1,852-test checkpoint. Hosted Colab/GPU remain pending.

## Native core and topology controls

Topology UI `b15b2f5` exposes attachment/motif settings with extension/adaptation
labels. Independent Chromium runs verified both construction families, editing,
saving, reopening, exports and exact repeated-row reconstruction.

Native core `83501d5` passed nine independent public-API arithmetic/roundtrip
cases spanning softmax, argmax and threshold emissions. Standards rejected private
test imports; `eed4876` repairs those tests through public entrypoints. Root reviewed
the exact test-only delta; original rejection remains retained. That historical core review did not cover later explorer, sampled-domain, vector
or intervention integrations; see the current checkpoint descriptions above. See [native variables](native-causal-variables.md).

## Fitted-parameter and typed-converter checkpoint

Source `66a09ee` adds reviewed fitted parameter laws, the typed converter library
and reproducible CPU measurements to the [vector/network checkpoint](issue-28-vector-network-checkpoint.md).
At this historical checkpoint, later population and converter workflows were
outside its result; they now have the separate checkpoint linked above. Network
input views remain a later candidate.

- Fitted parameters: `fe66402` passed independent NumPy law/final-state checks,
  reconstructed sklearn predictions, classifier-rule oracles, malformed record
  rejection, rollback and Chromium workflows. The combined `343f3f1` passed
  44 focused checks, four saved fitted-intervention cases and browser workflows.
  Parameter-law fidelity is distinct from backend and lifecycle fidelity.
- Typed converters: `c53d5ad` was rejected because nested neighbor_func geometry
  escaped admission. Repair `1b7a11e` charges hidden dimensions, workspace and
  row floors before evaluation, including sampled prefixes. Later workflow checks
  found an incompatible trace header; `55613ac` restores the shared envelope.
  Independent continuation passed all seven modes' arithmetic, raw replay,
  calibration/ancestral fits, tamper/rollback and four authored/sampled trace cases.
  Original failures remain retained. Repaired explorer/intervention candidate C
  is qualified separately by the later population/converter checkpoint.
- [CPU measurements](issue-28-network-resource-measurements.md) cover nine fixed
  cases, including 20,000 rows with eight features and 256 features with 16 rows.
  All passed generation, archive round-trip and regeneration; independent review
  verified a multipart archive. Process peak RSS includes imports and replay.
  These are shared-host cases, not maximum-combination or bulk-throughput proof.

Full source `66a09ee61c9760009d5a1bb0a9291b5979f6bc9f` passed 2,322 tests, one
skip and one warning in 1,144.64 seconds. Static gates passed. Exact-head receipt
and logs remain ignored in the release worktree under
`docs/evidence/issue-28-fitted-converter-release/`. No later source is qualified
by this result; no whole-issue completion follows.

## Remaining delivery obligations

Geometry archives now retain topology, width and observation sampling records,
shared mechanism decisions and all four stream boundaries. Cauchy, attachment
and motif/rewrite variants reach shared generation, inspection, resplitting and
supported task-control comparisons. This does not complete every topology or
observational profile in the accepted paper inventory.

The remaining scope also includes sampled converter/pipeline and structural-noise
options, native categorical variables and schemas, paper-specific mechanism and
network variants, matched/population hard and soft interventions, and all required
local/Colab editing and comparison workflows. Native categorical support cannot
be inferred from probabilistic label adapters. Task-level noise/separation pairs
cannot be counted as causal interventions.

Across-seed structural/functional diversity, filtering accounting, supported-size
and memory/throughput measurements, CPU/GPU agreement, actual browser/Colab
execution and inspectable portable evidence remain separate acceptance gates.
No paid or full-scale run is authorized by this design. Undisclosed source
algorithms remain explicitly unresolved; adaptations must not masquerade as exact
reproductions. No source option is closed by this status document.

## Bounded geometry census

At source checkpoint `a95422c` (source identical to `60f13ba`), 288 deterministic
CPU cases passed: 16 seeds for each combination of local/meta/global preference
mode, all-node/subset observation mode, and 2/8/32 nodes. Each case assigns 12
numerical input features and one target input channel, allocates converter spans,
and samples latent widths. An independent assignment count checks channel totals;
all cases and full records are retained, with no filtering or retries.

The retained procedure is
`docs/evidence/issue-28-parallel/geometry_census.py`; results, per-case hashes and
full records are in its `geometry-census/` directory. Reproduce from `/tmp/r0-28-parallel-integration`:

```sh
UV_CACHE_DIR=/tmp/r0-28-uv-cache \
UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv \
python3 scripts/run_check.py python docs/evidence/issue-28-parallel/geometry_census.py
```

Python 3.12.3 and NumPy 2.5.5 were observed. The complete component census
took 1.67 seconds on this run; this is not a full-generator throughput benchmark.
Peak memory was not measured. No categorical conversion, generated-table quality,
intervention, GPU, browser or Colab result follows from this census.


## Full-generation geometry census

At `b8d823412afc2fb7e56cc85ca332352048f4240c`, 36 attempted cases completed:
three topologies (Cauchy, attachment, motif/rewrite), three preference modes and
four seeds. Each uses nine nodes, 64 rows, four observed features, Gaussian roots,
linear functions, independent 16-row calibration and widths in [1, 4).
No attempt was filtered or retried. All recipe records, emitted arrays and
per-case receipts are retained locally in
`docs/evidence/issue-28-current-integration/full-geometry-census-v2/`.

Independent parent-order traversal measured four distinct topologies per family
across the four seeds (the three modes reuse each topology seed). Cauchy depths
were 0, 4, 5 and 8, retaining a valid completely disconnected draw; attachment and
motif depths were 3 and 4. All emitted values were finite; no observed feature had
zero sample variance. These are descriptive observations, not rejection rules.

Reproduce from `/tmp/r0-28-current-integration` using the retained program:

```sh
UV_CACHE_DIR=/tmp/r0-28-uv-cache \
UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv \
python3 scripts/run_check.py python \
  docs/evidence/issue-28-current-integration/full_geometry_census.py
```

The program intentionally refuses to overwrite its output directory; choose a new
output directory for another run. An initial harness setup omitted the required
Cauchy offset, failed before attempting any cases, and is retained separately.
Observed runtime was 6.94 seconds, Python 3.12.3/NumPy 2.5.5. Peak RSS was not
measured. This small Gaussian-linear census does not establish broad functional
diversity, filtering effectiveness, supported maxima, GPU or predictive quality.

Local browser evidence for repaired `3411bf9` is retained in
`/tmp/r0-28-workbench-repair/docs/evidence/issue-28-workbench-integration/`.
The independent pair probe forced a 0.001-second timeout, verified preserved
identities, reopened the successful pair and exported a CRC-valid ZIP containing
both datasets and the comparison card. Graph drill-down reconstructed repeated
rows with zero signal/target error. Mobile overflow and browser exceptions were
absent in the checked flow. Hosted Colab remains NOT_RUN.
