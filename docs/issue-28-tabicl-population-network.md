# Retained first-table TabICL MLP composition

`sample_tabicl_population_network` now joins the frozen affine network, internal
noise plan, sampled TabICL root profile and activation policy. It emits a
`TabICLPopulationNetwork` accepted by `generate_task`, recipe JSON decoding,
dataset ZIP storage and original-row inspection.

The caller supplies a `NetworkRecipe`, a `NetworkInnovationPlan` with
`profile="tabicl-9530bd6-placement"`, and a `SampledSourceRootProfile` selected
from the named TabICL normal, uniform or mixed profiles. The source network must
have identity activations and no separately configured root. Use
`TabICLActivationOptions` for scaling, individual scaling, Fourier profile and
catalog switches; an optional `TabICLActivationChoice` retains weighted logits.
Its catalog must match the options. Separate population and activation RNGs
make construction explicit and roll back together on failure.

The constructor draws root rows, normalizes categorical/Zipf columns on that
same table, and propagates those rows through the network. Each later activation
fits its first-population statistics on the actual preceding stage, including
its innovation. The record retains the normalized rows, normalization record,
raw root draws, both streams' initial/final snapshots, source controls, and
compiled graph. Population and graph storage are admitted before table draws;
final aggregate admission includes simultaneous replay. These estimates are
not measured operating-system memory limits.

Generation requires the exact retained seed/task ID. It checks construction
replay and supplies the original root rows to evaluation. Archive decoding also
replays construction, rejecting changed rows, controls, snapshots or pipelines.
Inspection checks task identities, schema, tensors, mechanism and execution
metadata before tracing requested original rows, including repeated row indices.
Regression, binary and multiclass readouts use the existing task adapters.

The population is one source table. Regenerating it or changing a saved group
boundary does not produce another independent source dataset. A fresh table
requires another construction with its own task identity and draws.

This is a composition constructor over a **caller-supplied network**. It does not
yet choose source depth/width/masks, own group/subgroup hyperparameters, implement
the causal readout geometry, or dispatch the final 70/30 mixture. Those remain
requirements of the complete source generator. The observed-feature root and
final-output constraints currently follow `NetworkRecipe`'s noncausal geometry.
Training benefit and 100M throughput remain unmeasured.
