# Review of the production follow-up

Two fresh-context reviewers inspected the uncommitted changes against baseline
`0600a10ee61a8b0956f8972c57f20e18e5961c2e`, the accepted production spec, AGENTS.md,
CODING_STANDARDS.md and module boundaries. Reviews were static and read-only.

## Standards

Initial substantive findings: unbound old archives could receive a new source
binding, and direct scaled CUDA inference lacked an autocast context. Both were
repaired: nonempty unbound inventory is rejected, and public scalar/batched
learner entrypoints establish BF16 autocast on the scaled CUDA path. The earlier
heuristic findings concerned nested catalog dictionaries and repeated profile
selection, not documented standard violations.

Final targeted review found no concrete defect in categorical CDF reuse or
numeric metadata aggregation. Exact Fraction boundaries, every categorical draw
check and original metadata guards/rejection order remain in place. No global
cache or skipped custody validation was introduced.

## Spec

Initial findings: buffered prefill missed batch-start deadlines; live prefill
missed the initial batch when reserving for stalls; target benchmarking reused a
finite training update allowance which warmup exhausted. Repairs include the
batch-start prefill formulas and a separate, wall-bounded benchmark update
allowance. Counterexamples for the two inventory calculations are retained as
public-facade tests. Original target training configuration remains in evidence.

Final targeted review found no additional concrete blocker in those repairs.
The reviewer confirmed the 1.5748× performance result is explicitly limited to its
fixed diagnostic and does not close the original 190× comparison.

Remaining scope is explicit: rolling-buffer execution, all-family boundary-domain
qualification and target-hardware qualification are pending. Review acceptance
of these particular changes is not production-readiness acceptance. CUDA was not
executed by either reviewer. Executed tests and benchmarks are recorded separately.

## Compact transport follow-up

Two fresh-context reviewers inspected compact export, codec, delivery integration,
CLI and public-facade tests. Both identified binding writes outside the staging
cap and consumption logs growing inside the capped inventory. Metadata writes now
reserve space before writing, and consumption events live in separate run storage.
Zero-byte export and repeated consumption at exact capacity are regression tests.
The spec reviewer also requested separate reader service-time evidence;
`compact_read` now records hash/decode/wall/CPU times and bytes. Both repair reviews
found no further concrete defect. Static review is separate from the executed
10-test compact/prepared check. Target GPU qualification remains pending.

## Integrated rolling, scaled model and graph cost review

A fresh spec reviewer checked rolling storage/recovery, compact delivery and
full-block/embedding chunking. It found that the first learner checkpoint's parent
directory entry was not explicitly fsynced before queue reclamation. Checkpoint
publication now synchronizes the directory and its parent chain; the reviewer
accepted that repair. The queue and evidence journal also synchronize their parent
chains. A separate integration defect found locally was passing the checkpoint
directory rather than its completed manifest to the queue hook; this is repaired.
Reopened queues also reject fresh checkpoint commits until learner restore has
completed, preventing replacement of the durable model binding with fresh weights.

The standards reviewer found no concrete defect in scoped record-cost reuse,
causal budget forwarding or production linear composition. It checked strong
references, mutable descendants, alias charges, cumulative limits, subtree depth,
first-error fallback and scope cleanup. Repeated attention constructor arguments
were optional maintenance feedback, not a blocking standard violation.

The local rolling trainer witness completes eight updates across checkpoint and
resume and compares model/optimizer state exactly with uninterrupted training.
Scaled model tests force very small chunk boundaries and compare predictions and
gradients for regression, binary and multiclass, including categories/missingness.
Those checks do not establish CUDA parity, A100 memory fit or production quality.
