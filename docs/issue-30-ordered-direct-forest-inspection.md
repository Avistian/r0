# Ordered observations on direct forests

The cross-family qualification run found that an otherwise valid direct forest
could be generated, transformed, archived and replayed, but
`priors.explain_generation` rejected it before tracing the observation stages.
The ordered inspector reused a TabICL validator that required a full GP execution
header. Direct forests intentionally emit only `implementation` and `device`.

The ordered path now delegates **only** the
`direct-forest-task-realized-r0-v1` source to the standalone forest validator from
PR281. That validator compares the complete source task against its exact frozen
replay, including the legitimate two-field header and every original row, before
any requested row window is selected. Other families retain their existing
validation. No field is silently dropped to make inspection succeed.

The public regression case combines an affine observation and MCAR on a fresh
forest-per-row task, requests rows7 and2, saves/reloads the archive, and requires
the identical inspection graph. Changing target row15 outside that requested
window is rejected. This is finite inspection/transport evidence, not a new tree
algorithm or source-distribution claim.

The [actual RED](research/ordered-direct-forest/red.log) records the old
`GP execution metadata schema differs` failure. The [focused run](research/ordered-direct-forest/focused.log)
contains40 passing new/standalone/ordered cases. Combined required checks remain
part of coordinator verification; this focused result is not exhaustive acceptance.

Per-task network construction-receipt authentication is a separate boundary.
This patch does not strip `construction_sampling`, weaken quality-selection
custody, or make unsupported inspection routes appear verified.
