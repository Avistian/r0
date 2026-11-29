# TabICL whole-table retries and postprocessing

This implements the generator control flow in pinned TabICL
[`_dataset.py`](https://github.com/soda-inria/tabicl/blob/9530bd65a7b806f6ad4f9f4335af745577e9d3cc/src/tabicl/prior/_dataset.py):
constant-feature removal and split repair (282–383), whole-table retries
(541–564), and optional predictive filtering (1415–1469).

`TabICLRetryRequest` wraps the dynamic source request. Group/subgroup controls,
shape and requested class count are selected once. Each whole-table attempt
gets new mechanism streams and a distinct row-innovation identity. Attempt zero
keeps the existing stream identities. Streams use r0's deterministic addressing;
they do not reproduce the original Torch RNG sequence.

After conversion, exact constant columns among the active features are removed
in order and the matrix is zero-padded to its original maximum width. No surviving
features rejects the candidate. Regression skips class checks. Classification
requires equal occupied class sets in context and query, with at least two
occupied classes. It does not require every requested class to be occupied.
An invalid split gets up to ten independent permutations of the original rows;
only a successful permutation changes the output order.

Filtering runs only after valid postprocessing and only on attempt indices zero
through five. Both flags default to false. Enabled filtering uses the pinned
25-tree, depth-six, bootstrap/OOB ExtraTrees regression procedure, shared
multichannel classification targets, and 200 fixed-seed bootstrap comparisons.
The retained backend is qualified for sklearn 1.9.1. Native OOB predictions and
decisions replay from saved splits, leaves and bootstrap rows without refitting.
This verifies retained consistency, not optimality of learned splits or training
benefit. Scientific benefit remains **NOT_MEASURED**.

The default is 100 full-table attempts, stopping at the first accepted candidate.
Source-compatible exhaustion returns the final candidate with explicit
`accepted=false` and `exhausted=true`. It must not be counted as a successful
training dataset. The optional `raise` policy raises `TabICLRetryExhausted` and
retains failed attempts on the exception. A smaller authored attempt cap is an
r0 operational extension. Resource/backend exceptions propagate immediately;
they are not silently converted into bad-table retries.

All attempts retain source constructions, postprocessing decisions and eligible
filter records. Each stage reserves the preceding evidence before construction.
The resulting conservative admission can reject a run before 100 attempts when
its declared budget is exhausted. It is not a process RSS guarantee. The example
presets declare a 1 GiB budget, and are tiny verification examples rather than
production throughput or 100M-dataset storage qualification.

The final tensor output applies column selection/padding and row permutation,
including scores and probabilities. Context is the prefix of the repaired row
order and query is the suffix. The raw carrier's feature count remains available
as provenance; the postprocessing record and mechanism card carry the resulting
active feature count, including zero for an exhausted no-feature candidate.

Coverage inspection distinguishes `committed` artifacts from
`accepted_by_source` datasets. It also reports `exhausted_by_source`,
`source_acceptance_unassessed`, the total retained `source_attempts`, and
`source_rejected_attempts`. The accepted target is outstanding until
`accepted_target_remaining` reaches zero; artifact completion alone does not
establish it. Accepted tag marginals use this narrower denominator. Other recipe
families without an explicit source acceptance contract remain unassessed,
rather than being automatically labelled accepted. These source decisions do
not certify scientific usefulness or downstream training quality.

Example CPU run (repeat the identical command to resume):

```bash
r0 generate --config configs/generation/tabicl-retried-mix-cpu.json \
  --out /path/to/persistent/output
```

`tabicl-retried-mlp-cpu.json` and `tabicl-retried-tree-cpu.json` select individual
mechanism families. These examples do not replace the broad method-coverage
campaign or the Colab guide. Full final-head verification remains pending.
