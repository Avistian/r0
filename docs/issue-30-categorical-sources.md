# Per-table categorical generator mixtures

`categorical_source_request` chooses one generator independently for each global
task ID using a reproducible, separate selection stream. It adds the selector
needed for source-qualified paper mixtures; it does not by itself reproduce
any paper's component priors. The [source contract review](research/0028-outer-mixture-contracts.md)
keeps those remaining composition requirements explicit.

Positive integer weights define exact rational selection probabilities. Zero
weights disable a component. Keys are canonicalized, and a PCG64 stream derived
from selector seed, episode seed and task ID draws an integer ticket over the
sum of weights. Cumulative weight intervals determine the component. Selection
uses no shared mutable RNG, consumes no source-generator draws, and does not
change with worker order, shard boundaries, resume or failed attempts.

This differs from `CoveragePlan`'s exact quotas and from campaign-level sampled
preferences. A 7:3 categorical mixture has probabilities 0.7/0.3; it does not
promise exactly seven and three choices in ten attempts. Rare components may
receive no draws in a finite run. Failures retain the selected family and ID;
retry attempts the same component, without rejection sampling or quota transfer.
Use explicit coverage strata when guaranteed family counts are required.

## Public workflow

Components are named one-task `RunRequest` templates. Each can use its own
recipe, per-task construction, observation policy and task shape. The outer run
owns episode seed, task interval, CPU execution, group size and resource caps.
Component construction seeds remain explicit. Component runtime headers are
replaced by the outer run's controls. Templates must have start zero and count
one. Nested categorical mixtures are rejected; flatten the component list.

```python
from dataclasses import replace
from pathlib import Path
from r0.modules import generation as g

# a and b are existing one-task RunRequests with fresh source generation.
request = g.categorical_source_request(
    (("family-a", 7, a), ("family-b", 3, b)),
    seed=57,
    selector_seed=30,
    count=12,
    group_size=4,
)
result = g.run_generation(request, Path("categorical-data"))
# Repeat with the identical request/output to verify and skip committed archives.
```

The saved CPU example mixes polynomial sources, fitted population forests and
direct tree ensembles with authored 4:3:3 weights. These are r0 choices, not
TabICL or Mitra weights:

```sh
r0 generate --config configs/generation/categorical-mixture-cpu.json --out categorical-data
```

For guarded large campaigns, keep the source template count at one and use the
existing lazy coverage shard planner:

```python
plan = g.CoveragePlan(
    (g.CoverageStratum("categorical", replace(request, count=1, start=0)),),
    total=100_000_000,
    shard_size=128,
)
# Persist plan.to_json(); execute bounded shards with run_coverage_shard.
```

Planning does not materialize 100M choices or fit all sources. The archive grouping
is unchanged: heterogeneous tasks share bounded ZIP groups rather than requiring
a directory per task. The outer transport header is a placeholder; each selected
component and saved task retain their actual geometry and target semantics.
`require_fresh=True` checks every positive-weight component against the existing
fresh-source admission contract. Disabling that check permits fixed mechanisms
but does not qualify them for a fresh-source coverage campaign.

## Custody and verification

Each archived recipe carries `outer_selection`: full weights, selected key,
integer ticket, seeds, global task ID, NumPy version and a digest of the complete
component policy. Resume checks the policy and selected request, including its
observation policy. The task constructor and graph trace verify and remove the
selection envelope before invoking ordinary source validation. Numerical source
IDs remain unchanged: choosing the same underlying source task through another
policy does not create a new source dataset.

A standalone archive can replay its selection draw and source. The run manifest
additionally binds the policy digest to complete component requests. Retain the
manifest, receipts and archives together; the digest alone is not proof of an
external paper's provenance. Replay uses the recorded NumPy environment.

Bounds are 64 components, weights 0–1,000,000,000 with positive total mass, and
the existing 1 MiB construction document. Source-specific limits still apply.
The implementation has no trained TabPFN prediction dependency.

Focused checks cover a literal integer-draw oracle, random-access IDs up to
99,999,999, non-quota counts, heterogeneous grouped archives, tampered receipts,
source numerical equality, observations, probability forests, actual-population
fits, tree ensembles, fresh-source admission and unchanged component choice on
failure/retry. The independent CLI example retained all 12 tasks, with four direct
ensembles, six polynomial sources and two fitted forests; repeated generation
preserved every ZIP hash. Raw logs remain ignored under
`docs/evidence/issue-30-categorical-source/`.

Full-check acceptance, hosted Colab reset recovery, production throughput/storage
and complete paper component profiles remain pending. No 100M execution or
predictive-benefit claim follows from a valid 100M plan.
