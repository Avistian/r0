# Validation experiments V10–V19: learner correctness, training behaviour and decisive comparisons

Part of the [validation plan](validation-plan.md) (ground rules, tooling, stages, threshold register). Rules marked **†** are starting guesses for the owner to set. Experiments for the priors are in [validation-priors.md](validation-priors.md).

## Stage 4: learner correctness

These need the first learner ([#31](https://github.com/Avistian/r0/issues/31),
[#32](https://github.com/Avistian/r0/issues/32)). They run before any large training job.

### V10. Exact-answer checks

- **Question:** does the model recover answers that are known exactly? A miss here is a bug
  in the loop, masks or loss, not a weak prior.
- **Setup:** (a) Gaussian-process regression with one-dimensional inputs: train on the GP
  prior, then compare predictions with the exact posterior from the `r0.modules.oracles` GP
  reference, over 1,000† fresh held-out tasks, including noiseless and near/far-query cases.
  (b) Binary and multiclass tasks from the beta–Bernoulli and Dirichlet–categorical priors,
  compared with the exact predictive probabilities. (c) Counterfactual: break the attention
  mask (let queries see query labels) and confirm the check fails. (d) Mis-specified
  oracle: compare against a GP with a wrong length scale and confirm the gap grows.
- **Metric:** mean held-out log-likelihood gap to the exact posterior (nats per query);
  absolute error of the predictive mean in posterior standard deviations; coverage of the
  central 90% interval; total variation distance for class probabilities.
- **Pass/fail:** thresholds are set in the ticket for the tiny learner before the run, and
  the starting guesses are: mean gap ≤ 0.02† nats, mean error ≤ 0.05† posterior standard
  deviations, 90% coverage between 0.88† and 0.92†, total variation ≤ 0.02†. `FAIL` if any
  is missed. The counterfactual (c) must fail the check and (d) must show a larger gap;
  otherwise the check cannot detect errors and the run is `INVALID`.
- **Cost:** CPU or a small GPU, minutes; under $1 (the project's research notes estimate this for the R0 sanity stage).
  A bounded CPU gate of two minutes is the target. **Depends on:** the first learner and
  training loop; oracles on `main`. **Order:** first in stage 4.

### V11. Invariance, isolation and challenges

- **Question:** does the model ignore things it should ignore and follow things it should
  follow?
- **Setup:** on 500† fresh prior tasks and the real development tables: (a) shuffle context
  row order; (b) permute feature columns together in context and query; (c) change query
  order and chunk size; (d) permute class labels consistently in context and query, and
  check the predictions permute with them; (e) change a query label and confirm nothing
  changes. Then run the paired challenges in the
  [challenge spec](specs/0024-challenges.md): column permutation, three-class
  remapping, affine extrapolation and nuisance reversal.
- **Metric:** largest and 95th-percentile absolute change in predicted probabilities (or in
  predictive mean, divided by the context target standard deviation); change in log loss;
  challenge pass or fail per pair.
- **Pass/fail:** where the architecture is exactly invariant (context row order, query
  order, chunking, query labels), the change must stay within floating-point tolerance,
  1e-4† for fp32. Where it is only approximately invariant (feature order, class
  permutation without ensembling), the 95th-percentile change must be ≤ 0.02† and the mean
  log-loss change ≤ 0.005†. A change in query labels must change nothing at all. Each
  challenge passes or fails on its own; no combined score.
- **Cost:** CPU. **Depends on:** V10, public challenges on `main`. **Order:** after V10.

## Stage 5: training behaviour

### V12. In-prior held-out loss

- **Question:** is the model learning the prior it is trained on, family by family?
- **Setup:** every training run logs loss on a fixed set of fresh synthetic tasks (new seed
  namespace), split by family, task type and size, at fixed step intervals. Include a
  check on whether tasks are reused across epochs: compare loss on seen and unseen tasks.
- **Metric:** held-out loss per slice (log loss divided by log of class count; squared
  error divided by context target variance); gap between seen and unseen tasks.
- **Pass/fail:** `PASS` if the smoothed curve falls and then flattens, if the seen–unseen
  gap stays under 5%†, and if no slice ends above the constant-predictor loss. A slice above
  the constant predictor, or a curve that rises after flattening, is `FAIL` for that run.
  Slices that sit at the constant-predictor loss are listed: they are either noise tasks or
  not learned.
- **Cost:** none beyond the run. **Depends on:** training loop (#32). **Order:** during
  every run.

### V13. Seed noise floor

- **Question:** how large is a difference between two runs of the same recipe with different
  seeds? Every later comparison needs this number.
- **Setup:** train the same learner and prior from five† different initialization seeds
  at the size used in V16. Score every run on the fixed development suite.
- **Metric:** standard deviation and range of the paired suite score across seeds.
- **Pass/fail:** none; the output is a number, recorded in the threshold register. If the
  noise floor is larger than the effect sizes V16 hopes to see, say so and choose more
  seeds or more tasks before running V16.
- **Cost:** five runs of the V16 size; with R1-size runs at $5–40 each, about $25–200 (an
  estimate from the $5–40 R1 range, unmeasured). **Depends on:** the V10 check
  passing. **Order:** before V14 and V16.

### V14. Scaling

- **Question:** does loss keep falling when tables, steps or compute grow, and is the
  prior or the model the limit?
- **Setup:** four budgets, each double the last (for example 1×, 2×, 4×, 8× tables), same
  learner and prior, three seeds each. Plot held-out in-prior loss and the real development
  score against tables seen, query targets seen and compute. Fit a power law with an offset
  to the in-prior loss.
- **Metric:** loss at each budget; fitted exponent and offset; improvement from the last
  doubling.
- **Pass/fail:** `PASS` if every doubling lowers the in-prior loss by more than the V13
  noise floor and the last doubling still improves by at least 1%†. If the last doubling
  gives less, the curve is flat: report that the model or prior is the bottleneck and
  stop adding compute. If the in-prior loss keeps falling but the real score does not, the
  prior and real data disagree; return to V6.
- **Cost:** budgets 1, 2, 4, 8 sum to 15 units, so three seeds cost about 5.6 times the
  largest run (three seeds × 15 / 8). The dollar amount is unknown until the Modal timing
  smoke test (T20) measures a run; at R1-size runs of $5–40 it would be about $28–224.
  **Depends on:** V13. **Order:** after V13.

### V15. In-prior calibration

- **Question:** are predictions calibrated on data drawn from the prior itself?
- **Setup:** on the V12 held-out tasks, compute reliability for classification and interval
  coverage for regression. The loss is a proper scoring rule over the prior, so calibration
  on prior data should be near perfect by design.
- **Metric:** expected calibration error with 15† equal-mass bins; coverage of central 50%,
  80% and 90% regression intervals.
- **Pass/fail:** `PASS` if calibration error ≤ 0.02† and each coverage is within 0.03† of
  nominal. A miss here is a training bug, not a prior mismatch. Miscalibration on real data
  with good in-prior calibration points to the prior (V19).
- **Cost:** none beyond the run. **Depends on:** V12. **Order:** at the end of each run.

## Stage 6: decisive comparisons

### V16. Paired prior ablation (Gate 4)

- **Question:** does prior B train a better model than prior A, with everything else
  equal?
- **Setup:** the same learner, paired initialization seeds, optimizer, preprocessing, target
  head and evaluation tasks. At least five† paired seeds. Compare first at an equal number
  of consumed query targets, then separately at equal end-to-end compute, charging
  generation and precomputation to the arm that used them. Never change the prior and the
  architecture together. Evaluate on a frozen development suite: fresh tasks from each
  named regime, held-out parameter combinations, and the real development tables. Carry
  forward the V9 leaders only.
- **Metric:** paired difference in primary loss, per dataset and seed. Primary:
  classification log loss divided by log of class count; regression squared error divided
  by context target variance. Secondary: Brier score, accuracy, ROC AUC, R², per-family
  failures, tail losses and calibration.
- **Pass/fail:** paired bootstrap over datasets and seeds, 95% intervals. `PASS` if the
  lower bound of the improvement is above the frozen practical margin (starting guess:
  1%† relative loss) and no critical subgroup regresses by more than its frozen tolerance
  (0.5%†). `FAIL` if a regression beyond tolerance is credible. Otherwise `INCONCLUSIVE`.
  The 0.02 probe margin from V4–V5 is not a training margin.
- **Cost:** unknown. With five seeds and two arms that is ten runs; at R1-size runs of
  $5–40 each, about $50–400 per comparison, and up to about twice that if the equal-compute
  comparison needs separate runs. This is an estimate from the $5–40 R1 range.
  **Depends on:** V13 (noise floor), V10 and V11 passing. **Order:** first of stage 6.

### V17. Cross-prior matrix

- **Question:** does a model trained on one prior do well on tasks from the others, and
  does a prior only look hard because it is noise?
- **Setup:** train the same learner on each candidate prior. Evaluate every model on fresh
  held-out tasks from every prior, and on the real development tables. Keep the diagonal
  (own prior) and off-diagonal losses. Normalize each column by the constant-predictor
  loss and by an exact or oracle loss where one exists.
- **Metric:** matrix of normalized losses; real-table score per model.
- **Pass/fail:** a prior earns credit only if models trained on it do well on other priors'
  tasks **and** on real tables. High loss on its own tasks that sits at the constant-
  predictor level marks noise, not difficulty, and earns no credit. Report as `PASS`,
  `FAIL` or `INCONCLUSIVE` per prior using the V16 margin and intervals.
- **Cost:** one training run per prior per seed; unknown, scales with the number of priors
  (n priors × five seeds runs). **Depends on:** V16 candidates, V13. **Order:** after V16.

### V18. Real benchmark against baselines and TabPFN v2

- **Question:** how does r0 compare with standard methods and TabPFN v2 on real tables?
- **Setup:** the frozen evaluation protocol: six datasets (development and milestone, one
  per task type each), 256 fixed query rows, three 256-row context draws, identical row
  selections for every predictor. Predictors: context mean or class frequency, ridge,
  logistic regression, histogram gradient boosting (frozen settings from the
  [comparison spec](specs/0026-offline-comparison.md)), `tabpfn==2.2.1` in its own
  environment, and the r0 model. This plan also wants **k-nearest neighbours,
  XGBoost and CatBoost**. They are not in the protocol today and need new adapters and
  dependencies (the repo rule is no new dependencies unless a ticket says so), so add them
  only through a new protocol version. *Tuned* XGBoost or
  CatBoost conflicts with the protocol's no-sweeps rule; run them as a clearly labelled
  supplementary set, never as the frozen result.
- **Metric:** primary Brier score (classification) and RMSE (regression), as in the
  protocol. Also log loss, accuracy and ROC AUC (binary), MAE and R² (regression). Gap to
  TabPFN: learner Brier minus TabPFN Brier; for regression, RMSE gap divided by the
  context-mean baseline RMSE. Report all three draws, means and min/max. Binary,
  multiclass and regression are reported separately, development separately from
  milestone, with no pooled score.
- **Pass/fail:** the protocol's quality target: the mean primary score must **strictly**
  beat context class frequency (classification) and context mean (regression); equality
  does not count. The R1 exit check adds: beat logistic regression and k-NN on the
  development track. Closeness to TabPFN is reported as a gap with no threshold, because
  the protocol sets no closeness margin; if the owner wants one, it must be set and
  frozen before the first milestone run (**†**). With one dataset per type and three
  correlated draws, no significance claim is made. One final milestone run per frozen
  checkpoint; the milestone is then used up.
- **Cost:** CPU for baselines and the r0 evaluation; TabPFN v2 on the same recorded CPU
  environment per the protocol (five minutes and 8 GiB per predictor, dataset and draw).
  Dollars unknown. **Depends on:** the human freeze of the evaluation protocol (pending),
  a frozen checkpoint from V16, #26 runner. **Order:** last. Development datasets may be
  used earlier for V9 and V16; milestone datasets are not.

### V19. Real-data calibration and uncertainty

- **Question:** are r0's probabilities and intervals trustworthy on real tables, compared
  with TabPFN v2 and logistic regression?
- **Setup:** reuse the V18 predictions. Compute reliability diagrams and expected
  calibration error (15† equal-mass bins), log loss next to accuracy, and for regression the
  coverage of central 50%, 80% and 90% intervals and the negative log-likelihood of the
  predictive distribution.
- **Metric:** ECE, log loss, interval coverage, in-prior minus real calibration error.
- **Pass/fail:** `PASS` if ECE is no more than 0.01† above the best of TabPFN v2 and
  logistic regression on each classification dataset, and each coverage is within 0.05†
  of nominal. Because V15 checks calibration on the prior, a gap here that V15 does not
  show points to a mismatch between the prior and real data, so return to V6 and V8.
  With one development and one milestone dataset per task type, no significance claim is possible; report numbers only.
- **Cost:** included in V18. **Depends on:** V15, V18. **Order:** with V18.

