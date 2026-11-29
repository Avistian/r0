# Whole graph passes after the first fit

`continue_batch_graph` advances a retained numerical or typed graph to another
population. Roots resample their base populations and root functions. Descendants
reuse the functions fitted during the first pass. Fitted standardization, L2
normalization and numerical/categorical converters remain fixed, while channel
weights, noise scale, node importance, categorical uniforms and structural noise
follow the later-pass sampling rules.

After constructing `result` from either the
[numerical first-pass example](issue-28-batch-graph-pass.md) or the
[typed first-pass example](issue-28-typed-batch-graph.md):

```python
from dataclasses import asdict
from r0.modules import priors

second = priors.continue_batch_graph(result, rows=7)
third = priors.continue_batch_graph(second, rows=5)
assert len(second.inputs) == 7
assert len(third.inputs) == 5
assert third.latest.initial == second.latest.final
assert priors.batch_continuation_from_dict(asdict(third)) == third
```

The continuation retains the first fit once and an ordered pass history. Every
pass records its index, row count, fresh root realizations, pipeline parameters,
final node states, readouts, categorical emissions, named registry, raw draws and
four initial/final stream snapshots. Child inputs are the final converted, noisy,
importance-scaled parent states from that same pass. Categorical captures precede
noise and importance; numerical captures retain their declared converter policy.

`inputs` and `scores` describe the latest pass. For typed graphs, `targets` exposes
the native numerical or categorical target capture. Numerical graphs retain
scores for their separate target adapter. Rows may vary from 1 to 20,000 subject
to resource admission; a mechanism may impose stricter fit constraints when a
fresh root function is sampled. Impossible draws fail without replacement.

Local/global/meta preferences continue from the original registry. Global named
scalars can stay constant while raw weights, roots and innovations change. All
work uses private copies of the previous final streams, so a failed later pass
cannot change earlier fits or advance the source. Retrying the same source gives
the same pass; advancing again requires passing the returned continuation.

The decoder validates pass indices and row bounds before restoring source RNGs,
then reconstructs the first fit and every later pass. Modified intermediate states,
captures, parameters, registries or stream snapshots reject. Metadata, retained
populations, categorical workspaces, descendant evaluation and fresh root fits are
bounded before construction; history and raw draws remain subject to final
aggregate admission. History is intentionally finite under those resource caps.

These are correlated populations from one retained graph, **not independent
source datasets for the 100M target**. This API provides graph execution and replay;
The source one-warm-up/one-emission option now has
[TrainingTask/archive/campaign integration](issue-28-warmup-datasets.md). Arbitrary
later-pass histories remain graph-level outputs. First-pass dataset generation and resume
remain available through the earlier guides. The implementation uses r0's explicit
streams and records; it does not claim bitwise upstream RNG equivalence.
