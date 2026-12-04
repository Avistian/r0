# I2 proposals continued into actual populations

`I2BatchGeometryRequest` wraps an existing I2 pipeline or parent geometry request.
Accepted proposal topology, observations and named scope continue into numeric
actual-row materialization. A rejected proposal envelope retains its failure
history; it never becomes a replacement successful task. First calibration rows
must equal the first population's rows. Optional explicit later row counts draw
fresh root populations and root parameters while retaining descendant fits, using
the existing batch continuation law.

The first population is an enclosed `MaterializedBatchGraphPass`, not a standalone
batch recipe. Its decoder checks the complete proposal scope, frozen function and
parent equations, exact calibration inputs, pipeline algebra, raw ownership and
stream endpoints. It does not refit first-population functions. Later passes replay
the existing fresh-root law; they are not described as having no root redraw.
All four caller streams advance to the final retained pass, atomically. Emission
requires the envelope's exact seed/task identity.

## Run locally

```sh
r0 generate --config configs/generation/i2-actual-batch-cpu.json --out /tmp/i2-batch
```

The same `GenerationRequest` works with `generation.online_tasks`; focused tests
compare saved and online bytes and retain zero trained tasks. Repeating the saved
request resumes it. Tests separately preserve exhausted-candidate sidecars across
resume, including the proposal transcript and exact construction identity.

## Numerical receipt and scope

[Receipt](research/i2-actual-batch/receipt.json) retains complete requests, four RNG
seeds, source hashes and archive hashes for a first 16-row population and a 24-row
continuation. Independent NumPy mean/std checks against first-population values
have maximum errors 1.67e-16 and 7.11e-15. Reconstructed inspection signals and
targets have zero error for both populations. These are bounded numerical examples,
not a claim that every admitted mechanism has an independent numerical oracle.

This integrates the actual-batch/later-pass lifecycle into accepted
proposal construction (I2.graph.01–06); existing parent reducers and numerical
pipelines remain their own component qualifications. Numeric `JointPipelinePrior`
is supported. Categorical converters and innovation-extended pipeline requests
are explicitly outside this numeric envelope. Categorical proposal continuation
and its actual/later populations are now connected by the separate
[typed I2 envelope](issue-28-i2-typed-actual-batch.md). No complete source/checkpoint prior or downstream
usefulness claim follows from this integration.
