# Vector and pipeline whole-function redraws

`sample_full_hyperprior_intervention(...,
version="full-hyperprior-intervention-r0-v2")` extends the existing public
constructor to vector equation outputs, frozen node pipelines, and targets read
from several nodes. The same optional `version` field is accepted in a
`GraphConstruction` with topology `full-hyperprior-intervention`.

Every node referenced by the target readout is protected. The selector draws
`ceil(0.05 * number_of_non_target_nodes)` eligible nodes, retaining their function
families and exact input/output widths. It redraws their complete supplied
function priors. Graph edges, roots, innovations, output channels and pipelines
remain unchanged. In particular, existing fitted pipeline calibration is retained;
this operation does not refit that calibration under the replacement mechanism.

Omitting `version` preserves v1, including its scalar, single-label, pipeline-free
admission and existing draw streams. Decoders and inspection recognize both
versions. A v2 vector record relabeled v1 is rejected. Unknown versions are
rejected before mechanism materialization.

The supported base remains `FunctionalCausalRecipe`. This is not a generic
whole-prior intervention adapter for every typed/native/converted graph class.
Supplied priors and independent Gaussian calibration remain explicit r0 laws,
not reconstructed undisclosed paper distributions.

## Check the actual datasets

Run `python scripts/run_check.py python scripts/full_hyperprior_vector_walkthrough.py
--out /tmp/r0-vector-example` with the repository verification environment.
The output directory must be new. The retained report covers 16 actual tasks:
two tasks for each of lin, quad, gp, tree, disc, em, mlp and prod. Each has a
2-channel mechanism, a retained tanh/importance pipeline, and three protected
label nodes. The independent score equations are `(x, y, -x-y)` from the observed
columns. The driver checks saved/online equality, frozen replay, public inspection
and zero new attempts on resume. It performs no training and no rerolls.

See [the finite witness report](research/full-hyperprior-vector/report.json).
This demonstrates those configurations, not every Cartesian composition or
training benefit. The public tests additionally cover regression descendants,
legacy admission, version forgery and fresh per-task delivery.
