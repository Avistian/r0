# Numerical failure reasons for query shifts and target noise

M30-03 requires numerical failures to remain distinguishable from invalid schemas
and resource admission. Finite input values can overflow during a query affine
shift or additional Gaussian/Laplace/Student target noise. These two computed-output
guards now raise the existing `NumericalGenerationError`, preserving their error
text and `ValueError` compatibility. Guarded generation therefore records
`generation-failure-v3` with `observation:numerical-nonfinite` instead of
`unclassified`. No values are clipped, substituted or retried.

Invalid caller inputs remain ordinary validation errors. Target-noise failure
continues rolling back its raw-draw transaction. Default resume retains the
original failure event without retrying the task or rewriting historical records.

Focused regression fixtures exercise actual finite-input overflow for both
operations, all three numeric target-noise laws, invalid nonfinite caller inputs,
and two guarded observation runs with unchanged failure logs on resume. RED/GREEN
logs are ignored under `docs/evidence/issue-30-numerical-failures/`.

This is a narrow classification improvement. Other kernels can still have
unclassified computed failures; non-I2 rejected-recipe retention and full M30-03
accounting are separate work. Full `make check`, smoke and eval-smoke are not
claimed by this focused verification.
