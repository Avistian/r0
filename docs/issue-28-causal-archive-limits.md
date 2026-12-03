# Caller-owned limits for legacy causal archives

The public `recipe_from_dict(record, limits=caller)` now refuses a causal-v1/v2
archive whose declared node, channel, parameter or working-memory ceiling exceeds
the caller's ceiling. The decoder checks this before node construction, and bounds
the raw JSON metadata before constructing frozen mechanisms. Passing an archive
never grants it permission to raise the caller's resource contract.

This corrects a defect exposed by the issue-28 family census: forward, layered and
redirection archives decoded despite a caller working-memory limit of one byte.
The original failed control results remain retained in the census packet.
Fifteen public refusal cases (five limit axes and three legacy profiles) failed
before the fix. Equal explicit limits still decode and regenerate the exact
original recipe bytes. Larger declared workloads remain possible by supplying
correspondingly explicit caller limits; nothing is clipped or silently downsized.

The legacy causal branch moves into `causal_recipe_decoding.py` because the shared
dispatcher was already at its file-size budget. Existing source-profile, activation,
weight, topology and pipeline decoding rules are preserved in that module.
This does not turn estimated tensor-memory admission into an OS-level RSS cap.
