# Bound saved and online source-quality retries

`generation.source_quality_request(source, policy, retry_seed=...)` opts a
complete run into the gates described in [source-quality policies](issue-28-source-quality-policies.md).
The ordinary request format and old identities are unchanged. This is a new
`source-quality-retry-r0-v1` construction, not a change to pinned TabICL retry.

```python
from r0.modules import generation as g, priors as p

source = g.RunRequest(p.LinearRecipe(), seed=202, count=2, max_seconds=60, max_bytes=16 * 1024**2)
request = g.source_quality_request(
    source,
    p.SourceQualityPolicy("op", signal_check=False, minimum_active_features=2),
    retry_seed=73,
)
# g.run_generation(request, output_directory)
# g.OnlineDatasetStream(request, workers=1)
```

Each original task ID owns a deterministic independent attempt stream. A fresh
source episode seed and a retention coin are addressed by construction seed,
outer seed, task ID and zero-based attempt index. Shape, split size and source
request stay fixed. Existing `RecipeSampling` resamples its public parameters
under the attempt seed; an authored fixed graph keeps its mechanisms fixed and
redraws rows. These two source lifecycles are deliberately not conflated.

Every completed candidate retains its full source recipe, seed, selected
columns, quality reason, coin and eligible frozen OOB forest. The first accepted
candidate stops the loop. Exhaustion returns the final valid candidate unchanged
and explicitly marks it **not accepted**; generation completion is not acceptance.
Counters report source attempts, rejections and exhaustion separately. Training
acknowledgment is still caller-owned. No automatic source-quality threshold is
applied to ordinary unwrapped runs.

On acceptance, only retained active columns reach the learner. Any column removal
clears source probabilities: even a constant in one finite sample can carry
population information. Original source parameters and its seed remain in the
attempt record. Rows, labels, scores and the split are not silently permuted.
An unexpected source/backend/resource error aborts without another draw and
retains earlier rejected candidates in a bounded atomic failure sidecar. Resume
checks its request identity, hash and frozen prefix; deleting it refuses resume.
The failed execution's error text is observed provenance, not proof that executing
it again would fail identically.

## Supported scope and remaining gaps

- CPU, fixed unbound linear/causal/functional/native/vector/converted recipes and
  the existing public `RecipeSampling` families. The default 20K row and existing
  function/forest budgets still apply; retained retry evidence has an additional
  aggregate encoded-byte guard.
- Version1 refuses nested dynamic `GraphConstruction`, observation wrappers and identity-bound
  emitted populations are explicitly refused. Generic construction archive
  matching can refit mechanisms; this wrapper does not introduce that behavior.
  [Version2](issue-28-dynamic-source-quality.md) adds bounded fresh converted/native
  construction and retained ordered observations. Full Kumo/Attic mixture acceptance
  remains separately qualified. This is not a full reproduction of either paper's prior.
- Kumo's source-level redraw after arbitrary generator failure is not implemented
  by the abort contract. Structural and signal rejections do redraw; unexpected
  execution errors stop with evidence. This distinction is a remaining source
  lifecycle qualification, not an undisclosed threshold.
- `explain_generation` refuses the outer quality task rather than using its outer
  seed to invent a different raw trace. Inspect the selected attempt's `source`
  recipe/seed explicitly, and map its columns through the retained column list.
  Request-bound saved/online replay validates every frozen attempt without OOB
  refitting. A general quality-aware graph visualizer is not part of this change.
- OOB diagnostics use all source rows, including query labels, for source
  rejection. They are never presented as context-only evaluation or downstream
  training quality. Statistical benefit remains `NOT_MEASURED`.

## Runnable controls and retained observations

Three compact configurations are in `configs/generation/{kumo,a1,op}-quality-cpu.json`.
Run `python scripts/inspect_source_quality.py --output /tmp/new-quality-packet`
from the activated repository environment to reproduce the six controls. The
script freezes selected names before generation, writes each effective config,
preserves full archives, verifies online identity and zero-training acknowledgment,
and checks resume generates nothing. Its receipt is written after each task.

`docs/research/source-quality/receipt.json` retains per-attempt MSE, p-value,
coin, reason and source/config/archive hashes. The Kumo example deliberately
copies an observed binary value into its target: OOB MSE is literally zero.
Stage1 rejects five easy candidates and accepts attempt5 without a filter;
stages2/3 retain attempt0 because coin0.49279444737617606 < 0.5. This is an easy
control, not a useful training task. The independently generated A1 noise control
exhausts two attempts (p=1 for both). OP accepts its one-active-column example and
rejects/exhausts the same declared shape when the authored minimum is two.

Earlier continuous-root threshold controls were not below the easy cutoff
(MSE/baseline about0.0594); those original outcomes remain in the receipt. The
literal target-copy control was added to exercise the exact branch, with the
same frozen seeds. No seed search or successful-only output replacement occurred.

Public tests additionally cover request/seed/task-ID mismatches, tampered reasons,
failed second-attempt sidecar retention, missing-sidecar refusal, pruning posterior
clearing, and a backend-faulted archive match. Focused checks are not exhaustive
paper-mixture acceptance or downstream usefulness proof.
