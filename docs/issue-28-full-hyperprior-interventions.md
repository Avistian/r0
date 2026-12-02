# Whole same-family soft interventions

This closes the missing whole-mechanism resampling capability in `TA.intervention.07`.
The earlier parameter-path policy remains available. It cannot change architecture;
this separate opt-in constructor can resample widths, layer counts, activations,
matrices, tree geometry, GP features and fitted cluster parameters through the
complete declared `JointFunctionPrior`.

## Source and explicit adaptations

[TAFFY v1 Appendix A.3](https://arxiv.org/html/2610.07559v1#A1.SS3) selects non-label
nodes uniformly without replacement, including hidden nodes, with
`ceil(0.05 * (m - 1))` selected for a scalar graph with one label. Soft interventions
retain the mechanism family and parents, redraw its parameters, and generate a
fresh population. The paper does not disclose complete family hyperparameter laws.

This implementation preserves those selection and surgery constraints. The caller
must supply one single-family `JointFunctionPrior` for every non-label node. Its
full supported law is sampled independently for each selected node. The fixed
`global` numerical/categorical sampling mode, independent node streams and
standard-normal calibration population are explicit r0 adaptations. They are not
claims that TAFFY used those priors. An authored base does not retain its historical
hyperprior, so callers must deliberately supply the intended law; family matching
alone cannot establish that historical provenance.

Supported families are linear, quadratic, random-feature GP, tree, discretization,
EM cluster, MLP and product (including the separate Kumo product family). Input and
output widths remain fixed, while internal architecture may change. The label,
parent relationships, roots, exogenous distributions and noise response/scales
remain unchanged. The source graph is immutable. Scalar functional graphs with one
label and no node pipelines are the supported boundary; a general network envelope
or multiclass score-vector graph is not silently converted.

## Public use

`sample_full_hyperprior_intervention(base, priors, seed=..., calibration_rows=16)`
returns a `FullHyperpriorInterventionRecipe`. `priors` follow increasing non-label
node indices. `generate_task`, `recipe_from_dict` and `explain_generation` accept
that frozen recipe. Its `runtime` is an ordinary population-mode
`CausalInterventionRecipe`, useful for explicit environment assembly; converting to
`runtime` deliberately drops the construction receipt, so retain the full recipe
when construction provenance is required.

For fresh mechanisms on every task, use `GraphConstruction` with these controls:

```python
construction = GraphConstruction(
    json.dumps(
        {
            "topology": "full-hyperprior-intervention",
            "base": asdict(base),
            "priors": [asdict(prior) for prior in priors],
            "calibration_rows": 16,
        }
    ),
    seed=73,
)
```

Pass it to `RunRequest(base.task, ..., construction=construction)`. The same request
works with `run_generation` and `OnlineDatasetStream`. The construction seed,
episode seed and task ID determine the mechanism. Context size and split do not
change that source identity. Acknowledge online items only after consumption; set
`used_for_training=False` for inspection or dataset checks.

## Custody and resource checks

The frozen envelope retains the original graph, complete priors, selected nodes,
per-node decision registries, realizations, calibration populations and raw/fit
primitive records. Decoding replays keyed selection/plans and primitive RNG records,
then binds every raw draw to its frozen function. Existing realization validators
check the equations and calibration algebra. It does not call the whole-function materializer or a learning backend during
archive validation. A coherent realization copied from a
different seed is rejected, even when its family and geometry match.

Plans use private keyed generators. Aggregate plan admission precedes matrix and
calibration allocation; cumulative retained raw records and the final full envelope
are separately bounded. Caller RNG state is never mutated. Refusals do not trigger
retries, clipping or a smaller replacement architecture. These are conservative
resource estimates, not measured RSS guarantees.

## Finite evidence

Run `scripts/full_hyperprior_walkthrough.py OUTPUT_DIRECTORY` through the repository
Python environment. It uses eight declared family cases and two task IDs each, with
no rerolls. It checks actual saved/online equality, frozen replay, public inspection,
unchanged causal base, zero-work resume and zero training acknowledgements. The
linear case has the independent scalar identity `Y = 3 * middle_slope * X`.
The compact receipt is `docs/examples/full-hyperprior-interventions/report.json`.

Public tests additionally cover architecture/activation changes across four fixed
MLP seeds, two simultaneously selected hidden nodes from different families,
context-split identity, schema tampering, family refusal and coherent cross-seed
receipt substitution. Inspection also rejects same-valued tensor dtype aliases while
accepting structurally valid historical execution metadata. Existing I2 continuation tests exercise the shared raw-binding
validator after its type boundary was generalized to a frozen structural interface.

This establishes bounded generator behavior and delivery. It does not establish a
useful difficulty distribution or foundation-model improvement; use the separate
learning-curve screen and downstream training gate for those questions.
