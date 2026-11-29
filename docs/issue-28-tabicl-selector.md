# TabICL activation selector

`sample_tabicl_activation_pipelines` constructs one frozen `CausalNodePipeline`
per independently supplied layer calibration matrix. `calibration_ids` names
those matrices and `rng` owns all sampling. The returned pipelines attach to
functional causal nodes and serialize through the existing recipe and dataset
archive formats.

The source pool has 18 simple types: tanh, leaky ReLU, ELU, identity, SELU, SiLU,
ReLU, softplus, ReLU6, hard tanh, positive-at-zero sign, Gaussian bump,
exponential, square root of absolute value, unit-interval indicator, sine,
square and absolute value. Ten equally weighted slots select a Fourier function.
Under the default r0 uniform-catalog law, `diverse=True` means half the probability chooses one shared type and half chooses
types independently for each layer. Sharing a type never shares its sampled
Fourier coefficients or random scale/shift parameters.

Options retain the source switches and explicit extensions:

- `random_functions=False` removes the ten Fourier slots.
- `scale=False` removes outer standardization and random scaling. Fourier still
  has its own input standardization.
- `diverse=False` always shares the selected type across layers.
- `individual=True` samples per-channel instead of shared Gaussian scale/shift.
- `profile="paper"` uses the paper's Fourier exponent distribution;
  `profile="pinned-code"` is the default. Their difference is described in the
  [Fourier contract](issue-28-tabicl-fourier.md).

A scaled simple activation has stages standardize, random scale/shift, activation.
A scaled Fourier activation has standardize, random scale/shift, standardize
again, Fourier. The inner statistics are fitted on the transformed independent
calibration values. The epsilon is retained at both stages; the second stage
cannot be silently canceled algebraically.

This implements a uniform selection adaptation over the catalog and numerical
composition in the
[pinned source](https://github.com/soda-inria/tabicl/blob/9530bd65a7b806f6ad4f9f4335af745577e9d3cc/src/tabicl/prior/_activations.py#L211-L258).
It uses explicit independent float64 calibration and a caller-owned NumPy RNG,
not source first-batch fitting or upstream mixed Torch/NumPy bit identity. Type
choices are drawn before per-layer numerical parameters. Archives retain the
realized stages and parameters; this API does not introduce a separate sampler
provenance record. The supplied samples must describe each layer's input;
the helper does not propagate them through a whole network or claim source
architecture/default-prior reproduction.

Aggregate worst-case channel, parameter and workspace limits apply before fitting
or sampling. Any later construction failure rolls back all caller RNG draws.
Nonfinite evaluation fails explicitly. Numerical variation is preserved rather
than retrying until an attractive function appears.

Fourteen focused selector tests cover all 18 simple types and ten Fourier slots,
five-engine type-choice oracles, fresh parameters under shared selection, both
Fourier profiles, shared/per-channel scaling, independent NumPy composed output,
aggregate rejection, late-failure RNG rollback and generated dataset JSON/ZIP
replay with repeated-row traces. Combined with component regressions, 38 checks
passed. Whole-issue acceptance still requires the remaining option audit and
current-head full checks; this is not a training reproduction result.

## Sequential compiler integration

The internal `tabicl_sequential.compile_tabicl_calibrated_network` composes an
already frozen, sequential affine network and a TabICL placement noise plan.
It leaves the first affine unchanged and inserts a separate activation pipeline
before each later affine. All activation types are selected together; numerical
parameters remain fresh per layer. Calibration replays one keyed population
through completed ancestors, so later statistics include earlier nonlinearities
and innovations. It does not use unrelated supplied samples for later layers.

The result is a normal frozen functional graph, with calibration identities and
sample digests in its standardization stages. Its stages use the same independent
float64 convention as the selector above. The compiler is internal: it does not
retain the source architecture sampler or enforce a batch/support lifecycle.
The full constructor still needs source root and architecture sampling, causal
readout selection, calibration lifecycle custody, and the outer mixture. This
compiler alone does not close the TabICL source profile or its 70/30 mixture.


## Pinned weighted factory option

`tabicl_activation_choice.sample_tabicl_activation_choice` returns a frozen
`TabICLActivationChoice`. The first logit is 1; remaining logits are independent
uniform draws on [-5, 6]. Softmax uses float32, then probabilities are promoted
and normalized for NumPy sampling. Pass this record as `choice=` to the selector
or sequential compiler. Its catalog switches must match the caller's switches.

Each layer independently draws a weighted catalog slot under these retained
probabilities. Diverse slots draw a uniform terminal activation from the base
catalog. The source's self-referencing diverse catalog can recurse; this helper
uses its equivalent terminal distribution, so it does not reproduce upstream
random draw counts. Numerical parameters remain independently sampled per layer.
`diverse=False` removes diverse factory slots; with a weighted choice record it
does not force all layers to share one type. Omitting `choice` preserves the
older uniform-catalog shared-versus-independent law and its exact replay.

The pinned [hyperparameter sampler](https://github.com/soda-inria/tabicl/blob/9530bd65a7b806f6ad4f9f4335af745577e9d3cc/src/tabicl/prior/_hp_sampling.py#L188-L205)
retains the probability vector in a factory. The [dataset call chain](https://github.com/soda-inria/tabicl/blob/9530bd65a7b806f6ad4f9f4335af745577e9d3cc/src/tabicl/prior/_dataset.py#L504-L741)
assigns its group/subgroup lifetime. The new numerical primitive leaves that
lifetime to its caller; the full generator still needs group/subgroup records.
Pipelines retain realized numerical stages, not this separate choice record.
This option is a source-law component, not complete source-prior acceptance.

## Explicit first-population calibration

The internal sequential compiler accepts `root_populations` and
`calibration_lifecycle="first-population"`. This mode requires the complete
original table row count and its single root binding. Prefix evaluation uses
those external rows before evaluating each affine and innovation; it does not
replace them with iid draws. Identity, geometry, finite values and aggregate
metadata are admitted before tensor allocation. Calibration IDs include the
retained population fingerprint.

Both outer and inner Fourier standardization stages retain
`tabicl-first-population-standardization-v1`, with the same sample-standard-
deviation and epsilon convention but a distinct lifecycle from independent
calibration. Stage JSON decoding preserves this distinction. Omitting these
options preserves existing independent-calibration identities.

The resulting internal graph does not itself store or enforce the external
population at generation time. The enclosing constructor must retain that
population and identity, supply it during generation and inspection, and prevent
reusing the batch-bound recipe at another task identity. The [retained population wrapper](issue-28-tabicl-population-network.md) now
provides generation, archive decoding and inspection with this binding. Source
architecture sampling and fresh-dispatch integration remain required.
