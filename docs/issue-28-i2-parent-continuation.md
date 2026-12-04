# I2 proposal continuation with parent-wise functions

`I2ParentGeometryRequest(proposals, GeometryParentRequest(...))` adds an explicit
`i2-parent-geometry-request-v3` contract. Its result is
`SampledI2ParentGeometry`, version `sampled-i2-parent-geometry-v3`. The original
plain and numerical-pipeline versions retain their existing fields and laws.

The accepted topology, observation layout, width plan, function choices and parent
reduction choices share the proposal loop's continued named preference scope.
Joint concatenation and separate ordered parent slices are distinct controls.
Optional numerical pipelines compose after the parent function, with separate
independent calibration populations. Proposal rejection/exhaustion performs no
parent-function work; resource failures publish no staged RNG updates.

Reopening uses frozen root and child-function decoders. Parent equations are
reconstructed from retained members, ordered slices and declared reductions.
Fit populations are checked by evaluating the finalized ancestor prefix, selecting
exact parent slices, or applying the retained members before neural-reducer
calibration. Raw primitives and weighted-reduction logits are independently bound
to the ledger. Pipeline normalization/warp algebra is verified as in PR196;
parent/root/function materializers are not called during archive decoding.

[The compact receipt](research/i2-parent-continuation/receipt.json) retains the
complete request and four initial seeds, six saved archive hashes, independent
NumPy sum/product/max/logsumexp/weighted arithmetic errors, a concat replay, and
one fitted-parent-plus-pipeline online/archive check with zero trained tasks.
The weighted reducer is explicitly an r0 extension, not an I2 source operator.
Seven focused tests check these equations, frozen decoder behavior and changed
fit-role/pipeline-population refusals. Together with the existing I2 tests,37
focused cases passed. The receipt binds executed implementation files by SHA256;
raw archives are retained locally under `/tmp/r0-i2-parent-receipt`.

The I2 proposal→parent composition for `I2.node.06`–`I2.node.13` is now implemented
with scoped verification. This does not turn independent calibration into the
source's actual incoming-batch lifecycle, add categorical converters to this
numerical envelope, prove every function/reducer/shape cross-product, or reproduce
a complete paper/checkpoint prior. Those enclosing lifecycle/typed integrations
remain separately assigned. The existing saved/online `tabicl-i2-geometry`
construction accepts the new nested request and retains its exact task address.
