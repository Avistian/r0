# I2 proposal continuation with numerical pipelines

`I2PipelineGeometryRequest(proposals, geometry)` accepts an explicit
`GeometryPipelineRequest`. Its version is `i2-pipeline-geometry-request-v2`;
`sample_i2_geometry` returns `SampledI2PipelineGeometry` with retained pipeline
realizations. The original plain request/envelope versions and their serialized
fields remain unchanged.

The proposal loop and accepted geometry tail share one named preference scope.
Channel widths are allocated before pipeline choices. The accepted graph then
fits independent node populations for channel standardization/importance, whole
node normalization, numerical converters, node importance and optional structural
innovations. Rejected/exhausted proposals perform no mechanism or pipeline work.
No pipeline is bolted onto an already emitted task, and query rows never enter
construction calibration.

Archive decoding replays the named choices and primitive raw transcripts, decodes
frozen function equations, and evaluates those equations at retained independent
calibration populations. It recomputes deterministic pipeline calibration algebra
(mean/std, normalization and warp constants) and checks every field and raw
interval. It does **not** call graph, root or function materializers or refit a
learned function. Extended innovation pipelines restore the original pre-pipeline
noise descriptor when verifying calibration. Wrong identity, altered populations,
raw intervals, runtime pipelines and version swaps refuse.

The existing `tabicl-i2-geometry` construction accepts the new nested request; the
same request therefore supports saved and online task generation. Six focused
checks cover linear/tree/GP frozen roundtrips with function materializers disabled,
an independent NumPy mean/std oracle, tampering, extended innovations, exhaustion,
archive equality and wrong-task refusal. The existing plain I2 tests remain
applicable. [The retained receipt](research/i2-pipeline-continuation/receipt.json)
contains its complete tiny request, two node calibration errors, task sample and
archive hash; recreate its four RNGs with seeds8,2,5,6 and generate seed19/task23.
Training is not run and acceptance is not predictive usefulness.

Scoped semantic status: `I2.node.01`–`I2.node.05` are implemented and verified for
this proposal-to-independent-numerical-pipeline composition (numeric statistics,
archive custody and saved/online integration). The source's actual-population
calibration lifecycle and categorical converters are different existing APIs and
are **not** claimed by this envelope. `I2.node.06`–`I2.node.13` parent compositions
remain implemented components without this proposal-envelope integration; that
integration is a separate required follow-up. Complete GraphSCM/Paper fidelity,
undisclosed source selections and downstream learning benefit remain unclaimed.
