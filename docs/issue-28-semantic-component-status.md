# Non-tree paper-option component status

This ledger reconciles 295 required/shared/undisclosed inventory rows for P1, P2,
PFN, I1, I2, G1, R0, A1, K1, TA, P25, P3 and P35. Original inventory files are
bound by SHA256 in [the summary](research/issue-28-semantic-status/summary.json).
The eight `options-*.csv` files contain exact IDs, unchanged requirement labels,
dispositions, status, scope-group key and documentation. Join the scope-group key
to the summary for public interfaces, qualifications and remaining work.

This is **component status, not complete paper-prior acceptance**. It preserves
205 scoped historical component verifications, 81 implemented components needing
further semantic qualification, and nine source-undisclosed entries. Historical
option audits retain their original author/reviewer/test boundaries; citing them
does not turn their evidence into a fresh independent review. The statuses mean:

- `implemented_verified`: linked option audits describe executable arithmetic,
  replay and admission evidence for the specified component and its stated scope.
- `implemented_unverified`: a relevant public component exists, but that exact
  source requirement or source-specific coupling has not been established.
- `missing`: a disclosed required assembly/operator is absent; the assembly table
  below records these separately from existing component status.
- `source_undisclosed`: the source does not identify a uniquely implementable
  algorithm. An authored alternative cannot discharge that disclosure gap.

A component can be verified while its complete source assembly is missing. No
inventory count, general API, source-family label or suite pass proves an entire
paper's sampler, selected checkpoint recipe or downstream training benefit.
L1/L2 and tree-owned rows are reconciled by #29; observation/mixture boundary rows
by #30. Some tree-backed I1/P2 component references overlap #29 intentionally;
this is not a disjoint count of unique algorithms. Specification anchors remain
separate and inherit their actual implementation obligations.

| Required source assembly or coupling | Current status and owner |
| --- | --- |
| P1 sampled width through latent output and internal readout | Implemented and scoped verified in PR188; versioned latent source, no invented class cap; runnable qualified example PR190. |
| Original PFN initializer and affine-then-hidden-activation ordering | Proposed scalar/initializer promotions146/149/158/160/162; corrected-order runnable example190. Selected source hyperparameters remain undisclosed. |
| I2 proposal continuation into numerical pipelines | Implemented and scoped verified in PR196; independent calibration is explicit, no function refitting during archive reopening. |
| I2 proposal continuation into parent functions | Missing from published main; issue28 implementation in progress. Existing standalone parent equations remain available. |
| I2 proposal continuation into categorical converters | Missing integration; requires typed channel reservations and source-scope continuation, not a scalar adapter substitution. |
| I2 proposal continuation into actual-batch/later-pass lifecycle | Missing integration; existing actual-batch and continuation components do not establish this enclosing proposal composition. |
| P1.boundary.06 cyclic feature-index rotation | Missing observation-stage integration, issue28 assigned. Pinned Appendix C.2.6 explicitly describes column-index shifts, not orthogonal matrix rotation. |
| K1.boundary.08 posthoc target recomputation | Missing observation-stage policy, issue28 assigned. Appendix A.4 discloses 10% tables,1–4 features and linear/MLP/GP mechanisms; unspecified parameter/choice laws stay explicit r0 declarations. |
| Complete P2 typed source mixture/configuration | Implemented components; exact assembled source mixture unverified. Redirection/Gamma transforms, cardinality rounding and prototype laws retain named adaptations. |
| A1 Dirichlet-frequency/native-softmax coupling | Existing frequency and native-emission components; source-coupled composition unverified. No finite-sample class balance guarantee. |
| TAFFY weighting, KL calibration and environment policy | Boundary rows owned by root/#30; hard/soft intervention components alone do not close this assembly. |

Source-undisclosed entries include P1's unnamed multivariate root and the named
A1/P25/P3/P35 disclosure records. Missing numerical ranges or sampler probabilities
for a disclosed algorithm are explicit authored choices, not excuses to omit the
algorithm; an unnamed algorithm remains source-undisclosed.

This ledger is a reviewable baseline for updating exact rows as the remaining
assemblies land. It does not mark issues closed or claim model training, hosted
execution, unbounded scale or scientific usefulness.
