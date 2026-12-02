# Categorical I2 exhaustion evidence

Categorical source runs reserve failed-candidate evidence space when a positive-weight
component uses the I2 geometry proposal constructor. A zero-weight component does not
reserve space. The same existing task-addressed selector resolves the effective source
request when exhaustion occurs; no fallback component is drawn.

The `categorical-i2-exhausted-candidate-evidence-v1` payload retains the full outer
selection receipt and the inner exhausted recipe, seed and global task ID. Readers
recompute the selection and bind the source to that effective request before accepting
the failure as terminal. Changing a selection, policy or source recipe cannot be hidden
by recomputing the sidecar checksum. Direct I2 sidecars retain their original v1 schema
and canonical bytes. Existing manifests continue binding the complete run request.

Insufficient evidence storage leaves the task pending with `STORAGE_LIMIT`. Resume
validates retained failures without redrawing or overwriting them; coverage inspection
uses the same reader. Nested categorical mixtures remain unsupported. This change does
not introduce an online failure log or acknowledge an online stream error.

Focused checks exercise real CLI exhaustion/resume, complete rejected proposals,
selection and source tampering with recomputed checksums, missing files, request drift,
positive/zero weights, insufficient storage and exact direct-payload compatibility.
These are custody checks, not scientific diversity or throughput qualification.
