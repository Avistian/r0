# Retained sources after observation failure

M30-03 requires rejected recipes to remain inspectable. When guarded generation
successfully constructs a source but its configured observation fails, the
original exception now carries the existing serialized source recipe to the
coordinator. No learner-facing task is emitted. The coordinator retains a bounded
`observation-source-sidecar-v1` file before recording a terminal failure.

The sidecar contains the frozen source record, a complete outer-request digest,
and the deterministic categorical selection receipt when applicable. Inspection
checks the captured source hash, task identity, complete request and selection
receipt, then decodes the frozen recipe;
it does not generate another task or fit an estimator. The public
`generation.load_observation_failure_source(event, failure_log, request)` returns
that verified record. Its `recipe` can be decoded through `priors.recipe_from_dict`
for an explicit replay of the source without the failed observation.

The original exception class, reason and stage remain unchanged. Existing I2
sidecar bytes/readers and old failure events remain supported. New observation
failure events include an additive evidence marker, and their attempt summaries
map the required source IDs to their separately retained capture-time hashes. Missing/changed sidecars, missing failure logs,
request drift and changed selection/source identities are rejected on resume.
This establishes consistency with the locally captured source, not scientific
source-law verification or authentication of an independently fabricated history.
Rehashing a changed sidecar cannot change the capture-time hash in its event or
attempt receipt. Coherently rewriting the entire bundle is not protected by these
unkeyed hashes. Inspection never reconstructs a construction request to prove its
generation law, because that could silently refit a backend.

Positive-weight observation components reserve half of the available post-metadata
storage for evidence; zero-weight components do not. If the encoded source exceeds
the available reserve, generation reports `STORAGE_LIMIT` and leaves the ID pending
rather than marking an uninspectable failure terminal. Default resume never retries
a recorded failure. Explicit retries retain separate historical attempts.

The added exception attribute is an immutable JSON string, not the source tensor
object; the runner retains event text and sidecar references, not exception objects
across tasks. The reserve bounds encoded storage, not Python process RSS.

Focused checks use an actual fitted TabForest source followed by overflowing
measurements, including categorical selection. They verify no-refit inspection
and source replay, altered payloads with recomputed hashes, invalid requests,
missing logs/references, bounded-storage pending/resume and legacy I2 compatibility.
Raw logs remain ignored under `docs/evidence/issue-30-observation-failure-evidence/`.

This covers configured observation failures after source construction. Failures
inside source construction/evaluation and arbitrary external producer failures
without a captured source are unchanged. Partial observation intermediates and
raw episode tensors are not retained by this recipe-only sidecar. Full checks and
large-scale execution are not claimed by these focused fixtures.
