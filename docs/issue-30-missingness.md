# Explicit missingness mechanisms (r0 extensions)

`draw_missingness(plan, inputs, rng=..., target=None, latent=None, limits=...)`
accepts a finite float64 pre-observation matrix. It returns full-width boolean
masks, conditional missingness probabilities, an input/driver/plan binding hash,
and initial/final NumPy generator snapshots. It does not modify inputs or a
structural equation. These are named r0 policies, not claims of reproducing a
particular paper/checkpoint.

| Mode | Probability and draw dependence |
| --- | --- |
| `mcar` | Explicit constant probability; independent uniform draw for each selected cell. |
| `row` | Explicit constant probability; one uniform draw per row, shared by selected columns. Rows remain present, possibly entirely missing; this does not delete observations. |
| `block` | Explicit constant probability; one draw per contiguous row block and selected column, repeated over that block. Final partial blocks are retained. Different selected columns draw independently. |
| `column` | One uniform draw per selected column, shared over all rows: an entire column can be absent. |
| `rectangle` | One uniform draw per contiguous row block, shared by every selected column. `block_rows` sets the block height; the last partial block is retained. |
| `monotone` | `probability` is a conditional dropout hazard per column in the declared order. Missingness is a suffix of that order. Marginal probability at position j (one-based) is `1 - (1 - probability)**j`. One uniform draw per row selects the suffix. |
| `mar` | `sigmoid(intercept + sum(coefficients[j] * inputs[drivers[j]]))`; independent cell draws conditional on named observed drivers. Driver columns cannot also be selected for masking in this plan. |
| `mnar-self` | `sigmoid(intercept + slope * inputs[row, column])` per selected cell; independent cell draws. |
| `mnar-target` | `sigmoid(intercept + slope * target[row])`; independent selected-cell draws conditional on the privileged numeric target driver. |
| `mnar-latent` | Same logistic law using a separately supplied privileged latent row driver. |

Fixed-probability modes require `probability`; logistic modes require it to be
`None`. MAR uses explicit coefficients, while the other logistic modes use slope.
No standardization, fitted intercept or realized missing-rate correction is hidden
inside these laws. In particular, a logistic intercept is not an expected table-wide
missingness percentage. Invalid/inactive control combinations are rejected.

Uniforms are drawn row-major in selected-column order; row mode draws rows×1,
block mode draws ceil(rows/block_rows)×selected-columns; column mode draws
1×selected-columns; rectangle mode draws ceil(rows/block_rows)×1; monotone mode
draws rows×1. Monotone probabilities use stable log/exponential arithmetic for
tiny hazards and handle hazard one explicitly. Column order is never sorted. Probabilities zero
and one still consume their declared draws. Empty/full realized masks, saturated
probabilities and all-missing rows/columns are retained. No repair, retries or
minimum observed-count condition is applied. Stable sigmoid evaluation avoids
exponential overflow; nonfinite linear logits fail rather than silently clipping.
Preflight and late failure preserve the caller-owned random stream.

The matrix is bounded to 20,000 rows and 256 columns with an explicit workspace
check. Target/latent drivers must be finite float64 vectors with one value per row.
Unused privileged drivers are rejected. The binding hash includes the complete
plan, input shape, input bytes and applicable driver bytes; changing values even
in currently unselected columns changes the binding. Generator snapshots also
retain engine/environment identity.

Independent checks cover probability formulas, exact uniform draws, row/block
sharing, untouched columns, initial-state replay, input binding, zero/full masks,
invalid conditioning and rollback on resource rejection or arithmetic overflow.

The kernel alone does not define a task archive. The single-stage observation
wrapper below retains raw inputs, driver provenance and schema. CLI configuration
is described below; ordered transformation composition remains pending. In a composed pipeline,
MAR conditioning columns must remain observed; checking only one plan is not enough
to claim that an arbitrary composition is MAR. Target-driven masks describe a
privileged generative assumption and must not expose query labels or driver arrays
to the learner. Authored category-dependent and tail-censoring laws are described below. Sampled
near-empty severity families, automatically extracted latent drivers and other
required #30 variants remain open.
Fixed high MCAR probabilities already allow almost-empty columns; whole-column
dropout is a separate all-or-none law. These new structured modes are named r0
extensions, not exact reconstructions of paper defaults.

## Observation tasks and privileged archives

`observe_missingness(task, plan, seed=..., latent=None,
latent_provenance=None, limits=...)` now applies one mask to an existing CPU
float64 task. It retains original inputs, conditional mask probabilities and
any numeric target/latent driver in `ObservationTruth`. Target-driven policies
use the original target encoding; latent policies require an explicit caller
provenance label. This label records an assertion, not independent proof of the
latent driver's scientific origin.

The observed task keeps targets, scores, context/query indices and feature schema.
Its source/episode identities change to include the observation specification and
value binding. Its recipe record retains the plan, separate observation seed,
source identities, RNG snapshots and binding. PCG64 is keyed by a separate domain,
observation seed and original episode seed/task ID. Structural equations and their
mechanism record remain unchanged. Already-masked/observed tasks are rejected. Optional ordered measurement stages
may precede this mask, as documented in [measurement pipelines](issue-30-measurements.md);
arbitrary interleaved mask/transform compositions remain open.

`save_group` places raw inputs, probabilities and optional driver in `truth.npz`,
with provenance in the privileged task card. `predictor.npz` contains only observed
inputs, context targets and their missing masks. Loading reconstructs and validates
the observation: masks, probabilities, source-value binding, RNG replay, present
values and identities must agree. Removing required truth while retaining the
observation declaration is rejected. This validation checks the observation layer
against retained source values; it does not by itself re-run every source generator.

`restore_observation_source(task)` returns retained complete source inputs and
original identities/recipe for separate source replay and `explain_generation`.
Tests compare restored source episodes and structural traces with the originals.
Direct structural inspection of the masked task is not yet an integrated trace;
use the explicit source-restoration helper. CLI request transport now applies this wrapper after source generation, as described
below.


## CLI requests and resume

`RunRequest.observation` accepts `ObservationRequest(plan, seed=30, latent=(),
latent_provenance=None)`. JSON configuration uses the corresponding `observation`
object; its `plan` contains the `MissingnessPlan` fields. Arrays in JSON become
immutable tuples during guarded decoding. Runs with observations currently require
CPU. Omit `observation` for unchanged source-only generation and run-header layout.

```sh
r0 generate --config configs/generation/observed-tree-ensemble-cpu.json --out /tmp/observed-tree-ensembles
```

The example samples a hard/soft/categorical tree ensemble, then applies self-value
MNAR masking to both columns. Family selection and tree construction receipts remain
in the source record alongside the observation receipt. Re-running the command
validates retained observation truth and completes without regenerating saved tasks.
Changing the plan, observation seed or other run controls requires another output
directory. Observation plans are also checked against each producer result.

For `mnar-latent`, configuration may include an explicitly authored numeric `latent`
vector with one value per generated row and a nonempty `latent_provenance` label.
That vector is reused by row position across tasks in the run; it is not silently
sampled from a causal mechanism. Request validation binds the retained driver to
the exact configured values. Automatic extraction of named generator latent nodes
and richer latent-driver policies remain open. Target-driven masks instead use each
generated task's numeric targets, retained only in privileged truth.

Resume first checks the underlying source recipe and observation controls, then
loads and replays masks/probabilities against retained source values. Existing
specialized source validators receive the restored unmasked task. Tests exercise
all ten modes through JSON/guarded generation, reject changed observation requests,
and verify zero-generation resume and latent-driver binding. End-to-end source
family coverage beyond the inspected examples remains part of the broader audit.

## Tail and category censoring

`MissingnessPlan("censor", columns, probability=p, censoring=MissingnessCensor(...))`
uses an explicit predicate to determine eligible cells. Every selected cell still
consumes one uniform draw, including ineligible cells and probabilities zero/one.
Its missing probability is `p` when eligible and zero otherwise. A probability of
one gives deterministic censoring while retaining the same draw protocol.

| Predicate | Eligible values |
| --- | --- |
| `lower`, one threshold | Strictly below the threshold. |
| `upper`, one threshold | Strictly above the threshold. |
| `inside`, ordered lower/upper | Inside the closed interval, including both boundaries. |
| `outside`, ordered lower/upper | Strictly outside that interval; boundary values stay observed. |
| `categories`, distinct integer codes | Exactly one of the declared category codes. |

With `driver=None`, each selected column uses its own values, an explicitly
informative/self-dependent masking assumption. A named `driver` column instead
supplies each row's predicate for every selected column; that driver must not be
masked by this plan. Draws remain independent between eligible cells even when
they share a conditioning column. This supports observed-category-dependent and
other-column tail masks without hiding the conditioning variable.

Predicates see values after the configured quantile, measurement and encoding
stages. Thresholds are frozen external controls, not quantiles fitted on query
rows. Category rules operate on integer encodings; task-level admission requires
binary/categorical/ordinal schema and codes within its declared vocabulary.
An eligible category may be absent in a realized table; no repair is performed.
The low-level numeric kernel can evaluate the predicate without a task schema.

The complete predicate and driver column are part of the saved plan, value binding
and observation identity. Existing non-censoring plan records omit the new unused
field, preserving their binding hashes, coverage manifests and run headers.
`missingness_plan_record` and `missingness_plan_from_dict` provide this canonical
transport. Schema and mask replay are validated again on archive loading.

`configs/generation/category-censor-polynomial-cpu.json` encodes the last feature
into low/middle/high categories, keeps that driver observed, and masks the other
seven features with probability 0.8 in low/high rows. The two-task CLI pilot's
saved category codes, conditional probabilities, masks and final RNG state match
an independent NumPy calculation. An earlier four-shard notebook pilot resumes
with zero new tasks and unchanged manifest/archive bytes. Evidence is gitignored
under `docs/evidence/issue-30-censoring/`.

These are named r0 extensions. Sampled thresholds/severity/shared preferences,
automatically extracted latent drivers, indicators and arbitrary multi-mask stage
composition remain separate unfinished requirements.
