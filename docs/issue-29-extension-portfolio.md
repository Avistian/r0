# Finite extension and oblivious tree acceptance evidence

On frozen source `03c2c74a84506778842373dc7fbc873216fb5d4e`, the additional
portfolio completed **384 extension cells and 18 oblivious cells**, all verified,
with zero failed or pending declared cells. This fills the sampled portfolio
reporting gap beside the existing direct and fitted reports; it adds no generator
algorithm or filtering policy.

The extension manifest is the complete finite cross of eight families (hard,
soft, categorical, mixed, and their pruned variants), depths 0/3, four model-leaf
families (constant, linear, tanh, sine), regression/binary/three-class adapters,
and two construction seeds. Each task has 64 rows, 48 context rows and two
features. Continuous families use Gaussian roots; categorical/mixed families
use one Gaussian and one four-category coordinate. The requested family and leaf
are fixed within each cell; depth-three pruned draws may still realize a balanced
shape. No such draw is discarded. These are authored r0 profiles, not paper priors.

The 18 oblivious cells cross three task adapters, three source-plan seeds and two
independent 32-row calibration schemas (Gaussian, or a constant second column).
The source sampler determines tree count and depth; both are retained, not forced
to match the extension budget. Constant calibration is a feature-preference
stress case; evaluation roots remain Gaussian. Frozen independent calibration is
an explicit lifetime adaptation, not upstream same-batch fitting. Class adapters
are r0 standalone wrappers over vector/scalar tree scores.

## Independent arithmetic and saved evidence

The oracle reads exported records, follows scalar `<=` hard-tree paths, evaluates
leaf affine/tanh/sine models with NumPy, and reconstructs soft branching through
normalized exponentials and path mass. Oblivious routes use the literal integer
`sum(2**level if x[feature] > threshold else 0)` and average reached leaf vectors.
The oracle does not call the generator's function or label evaluator. A separate
literal calibration checks -2/3 hard-stump answers at .24/.25/.26, soft equality
mass .5/.5 and score .5, affine answers, and correlation -1. Unsupported network
controls are refused by this deliberately bounded interpreter. A subsequent source
review added explicit binary-gate geometry, zero child-input coefficients and
unchanged child-selector checks; all 96 retained soft records satisfy them, and
a forged child-conditioned gate is refused. No numerical campaign was repeated.

Every generated score agrees within tolerance `atol=rtol=1e-12`. Observed maximum
absolute errors were `8.88e-16` for extensions and `1.11e-16` for oblivious trees.
Every task was saved, loaded and independently regenerated from its saved recipe;
inputs and sampled targets match exactly. Classification reporting compares
noiseless scores/decisions separately from realized sampled class counts; it does
not substitute deterministic decisions for stochastic target labels.

[Extension cells](examples/tree-portfolio/extensions-cells/) and
[oblivious cells](examples/tree-portfolio/oblivious-cells/) retain requested
parameters, realized depth/leaf count, occupancy, entropy, class counts, archive
bytes, signatures and separate construction, fitting, generation, independent
evaluation, save, load and replay timings. Fitting is NOT_APPLICABLE/null for
extensions. There are 571 unoccupied extension leaves and 1,461 unoccupied
oblivious leaves; soft entries use path probability mass rather than hard visits.
Oblivious entropy is joint entropy of uniformly selected tree and reached leaf;
it must not be compared directly to a single tree's entropy without removing the
tree-index contribution. No separate observation stage is applied here.

[192 extension pairs](examples/tree-portfolio/extensions-pairs/) and
[45 oblivious pairs](examples/tree-portfolio/oblivious-pairs.csv) compare five fixed
shared rows. Regression uses Pearson correlation, null for constants;
classification uses threshold/argmax decision disagreement, never numeric label
correlation. Oblivious pairs include comparisons between calibration schemas.
Five-row equality is only a finite response signature, not mathematical function
identity or a population correlation estimate.

The extension grid contains 96 duplicate recipe records and 240 duplicate
five-probe responses beyond the first occurrences; oblivious cells contain zero
and six respectively. Reusing the same seed across deliberately matched family,
leaf and adapter controls explains expected coincidences, especially stumps and
binary/regression score laws. These repeats remain in denominators and are not
counted as independent diversity. The summaries retain marginal counts and the
CSV retains every joint cell.

Four worked cards retain sampled numerical routing/leaf records and three original rows,
paths/masses and independent scores: [hard](examples/tree-portfolio/worked-0024.json),
[soft](examples/tree-portfolio/worked-0072.json),
[categorical](examples/tree-portfolio/worked-0120.json), and
[mixed](examples/tree-portfolio/worked-0168.json). They are predetermined first
seed/depth-three/constant-regression cells, not selected for interesting outcomes.

## Reproduction and limits

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python scripts/run_check.py python scripts/tree_portfolio/run.py --out /tmp/extension-new
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python scripts/run_check.py python scripts/tree_portfolio/run.py --oblivious --out /tmp/oblivious-new
```

The manifest is written before generation. Every requested cell begins PENDING
and ends VERIFIED or FAILED, including failure cost and reason; no rerolls occur.
The complete local packets `/tmp/issue29-extension-final` and
`/tmp/issue29-oblivious-v2` contain all archives, raw rows, construction receipts,
observed driver snapshots and file-hash manifests. Their hash identities are in
the published summaries. Scripts ran against the frozen integration source;
the PR itself is a narrow main-based script/document change. Later formatting
and the additive oblivious driver do not rewrite the observed extension packet.

The retained [verifier development history](examples/tree-portfolio/verifier-development.json)
contains an initial 16-cell extension pilot and 18-cell oblivious attempt that
failed on incorrect verifier JSON field names. Corrected extension pilot:16/16;
corrected full runs:384/384 and18/18. These were verifier authoring failures, not
generator failures or silently discarded rare cases. Raw packets remain intact.

This is finite operation and lifecycle evidence, not the full hyperparameter
Cartesian product, every feature population, all ensembles, exact source-prior
reproduction, production throughput or downstream training benefit. The existing
90-cell backend matrix and 48-task direct report cover their separate budgets,
resampling, backend parity and structural metrics. Backend/library versions,
source unknowns and unsupported compositions keep their existing qualifications.
