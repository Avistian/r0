# Retained class-frequency priors and frozen quantile conversion

[TabAbax v1 §3.3](https://arxiv.org/html/2611.00562v1#S3.SS3) identifies a Dirichlet
prior for class frequencies. It does not specify the concentration settings or
the coupling between these frequencies and a signal. Additional distributions
are unnamed. `ClassFrequencyPrior` therefore requires explicit concentrations;
the quantile conversion below is a named r0 reconstruction. It does not claim to
reproduce the undisclosed full TabAbax generator or its rejection policy.

```python
import json
from dataclasses import asdict
import numpy as np
from r0.modules import priors as p

prior = p.ClassFrequencyPrior((0.5, 1.0, 3.0))
calibration = np.linspace(-3.0, 3.0, 128)
fit = p.fit_class_frequencies(prior, calibration, rng=np.random.default_rng(31))
saved = json.dumps(asdict(fit))
restored = p.class_frequency_fit_from_dict(json.loads(saved))
labels = p.apply_class_frequencies(restored, np.array([-4.0, 0.0, 4.0]))
assert labels.shape == (3,)
```

Symmetric or asymmetric positive concentration vectors define 2–1024 declared
classes. One retained Gamma draw per class is normalized into a Dirichlet mass
vector. Max scaling avoids overflow in the sum. Underflowed or invalid masses
reject without retries, clipping or probability floors. Caller RNG state commits
only after fitting and metadata admission succeed.

The caller supplies the scalar calibration population. Linear empirical quantiles
at cumulative mass levels define frozen thresholds. Later queries never refit
thresholds or change the sampled masses. Ties map to the higher class; repeated
thresholds and missing classes are retained. Constant calibration can consequently
emit only one class. No counts, labels, or categories are injected to repair it.
The sampled masses are **not a guarantee of finite-sample class frequencies**;
query-distribution shift and ties can change observed proportions substantially.

The fit retains its full calibration population/digest, prior, thresholds, masses,
raw draws, initial/final RNG snapshots and declared limits. JSON decoding admits
metadata and row/class bounds before RNG restoration, regenerates the complete
fit and rejects altered records. Queries admit row/working-memory bounds and
require finite float64 scalar values. Numerical overflow in quantile interpolation
rejects and rolls back the draw, rather than retaining an infinite cutpoint.

Dataset recipes, archive-producer validation and resume are now available below.
Endogenous categorical-node integration remains outstanding; existing native
categorical targets are not silently relabelled. It does not
close all of `A1.structure.09`, the unnamed frequency catalog, or the broader
#30 target/difficulty requirements. Valid weak and absent-class cases stay valid.

Focused evidence is gitignored under `docs/evidence/issue-28-class-frequency/`.
It covers independent Gamma/quantile arithmetic across five RNG engines, saved
replay, fixed-query prefix behavior, exact ties, missing classes, pre-RNG malformed
geometry, underflow and late-failure rollback. Full-suite and hosted Colab
qualification remain separate.

## Generate, save and resume classification datasets

```sh
r0 generate --config configs/generation/class-frequency-cpu.json --out frequency-run
```

This example generates three source tasks with one task per archive. Repeat the
same command/output after interruption: completed archives are verified and
skipped, while incomplete task IDs regenerate their original source and fit.
Keep the configuration and output on persistent storage when using Colab.

The corresponding Python recipe is:

```python
from r0.modules import priors as p

source = p.LinearRecipe(
    rows=64,
    context_rows=32,
    features=4,
    active_features=3,
    signal_features=4,
    noise_ratio=0.2,
)
recipe = p.ClassFrequencyRecipe(
    source,
    p.ClassFrequencyPrior((0.2, 0.5, 2.0)),
    population="support",
)
task = p.generate_task(recipe, seed=31, task_id=0)
assert p.validate_class_frequency_task(task) == recipe
```

`support` fits thresholds only to the source's context labels, using its original
context indices. Query labels do not enter that fit. The explicit `population`
policy instead fits all emitted regression labels, including query rows; it is a
generative batch construction, not context-only preprocessing. The retained fit,
fit indices, original targets and source record live in privileged metadata.
Neither policy promises exact realized proportions or every class appearing.

The adapter accepts regression sources with shared task controls, including
numeric and typed actual-batch recipes. Source predictors, feature schemas and
splits are preserved. It rejects existing classification targets and nested
frequency adapters. Labels use `adapter-v1`; probabilities are one-hot encodings
of the realized labels, **not conditional probabilities given the predictors**.
Source target noise, when configured, is applied before frequency conversion.
The task interface's class-count limit also applies to this wrapper.

A separate keyed stream draws frequency masses for each seed/task ID. Source
identity binds the underlying source, fit policy and complete fit; episode
identity additionally binds the original split. Retained source count/identity
restrictions still apply through the wrapper. New frequency metadata cannot
relabel a frozen source as a multi-dataset construction. Direct wrapper requests require CPU and an explicit source recipe. The fresh
construction adapter below also supports coverage campaigns.

`validate_class_frequency_task` regenerates the source and fit and compares task
arrays and metadata. Producers run this check before saving a completion receipt.
`explain_generation(task, [15, 0, 15])` exposes original regression values, sampled
masses, thresholds, fit rows and emitted labels without an explorer. Saved archives
can be loaded with `generation.load_group`; apply the semantic validator when
checking numeric replay. This does not establish the full upstream frequency
coupling, endogenous conversion, broader frequency families or 100M coverage.

## Fresh source graphs in coverage campaigns

```sh
r0 generate --config configs/generation/frequency-graph-cpu.json --out frequency-graphs
```

This example draws two fresh typed regression graphs, executes each graph's
warm-up lifecycle, then fits support-only class-frequency thresholds. The feature
schemas stay typed and the three-class output is explicitly adapted. Repeat the
same command/output to resume completed groups without duplication.

```python
from dataclasses import replace
from pathlib import Path
from r0.modules import generation as g, priors as p

source = g.load_request(Path("configs/generation/actual-batch-graph-cpu.json"))
assert source.construction is not None
construction = g.class_frequency_construction(
    source.construction,
    p.ClassFrequencyPrior((0.2, 0.5, 2.0)),
)
request = replace(
    source,
    recipe=p.recipe_from_dict(construction.task_record()),
    construction=construction,
    count=1,
    start=0,
)
plan = g.CoveragePlan((g.CoverageStratum("frequency", request),), total=2, shard_size=1)
assert plan.require_fresh
```

Qualified sources are numeric/typed actual-batch graphs (including warm-up),
explicit `per_task_construction` sources, and sampled tree-extension/ensemble
constructions. Fixed-mode or nested frequency constructions and classification
sources reject. Unsupported constructions are not silently promoted to fresh
sources. Source seed, run seed and task ID retain the underlying constructor's
stream policy; the frequency draw uses a separate keyed stream.

Run requests retain the complete source controls. Producer matching reconstructs
the expected source recipe for each task ID before numeric semantic validation.
Changing IDs or source controls cannot be accepted merely because labels replay
under the changed recipe. A coverage plan may use this qualified constructor with
its fresh-source gate enabled; standalone retained recipes remain ineligible.
This adds an available composition, not measured 100M diversity or the complete
upstream class-frequency coupling. Existing versioned campaign presets are not
silently expanded by the new helper.

### Explicit campaign allocation

`generator_campaign(version="generator-campaign-candidate-v6")` includes the 244
V5 strata plus 128 frequency-adapted strata. The new grid crosses eight graph
function families, first-pass/warm-up lifecycles, four explicit concentration
profiles, and support/population calibration policies. Profiles are binary sparse
`(0.2, 0.2)`, binary concentrated `(10, 10)`, multiclass sparse `(0.2, 0.2, 0.2)`,
and multiclass asymmetric `(0.2, 0.5, 2)`. These are r0 coverage choices, not inferred
paper defaults. Sparse profiles can produce absent classes; no balance repair or
rejection conceals those outcomes. Concentrated profiles favor balanced latent
frequencies but do not guarantee balanced finite labels.

The 372-cell pilot requires at least 744 proposals with a floor of two per cell.
Existing campaign versions and the notebook default remain unchanged. A 100M plan
allocates independent source tasks, but is not proof of throughput, storage cost,
near-duplicate diversity, scientific quality, or coverage of every paper method.
The regression source is freshly constructed for each task; class adaptation is
explicitly tagged `r0-quantile-adapter` and does not replace native categorical
source generation. All 128 added cells now have a [measured local pilot and semantic audit](issue-30-frequency-campaign.md).
The full combined mixture and production-scale behavior remain unqualified.

### Inspect finite class balance before scaling

After creating or reloading an adapted task, use
`report = priors.class_frequency_diagnostics(task)` (with `priors` imported from
`r0.modules`). This verifies semantic replay before reporting JSON-compatible
counts and fractions for all rows, support and query separately. Each population
retains zero-count classes, a single-class flag and total variation between its
observed fractions and the sampled Dirichlet masses. The latter is a descriptive
finite-sample discrepancy, not a significance test or conditional-probability
calibration score.

The report also records threshold ties, fit-row count, query rows used for fitting,
and the number/fraction of query labels absent from support. Support-only fitting
must report zero query-fit rows; the explicit population policy exposes its query
participation. A single support row can collapse thresholds and leave most classes
absent. This is retained and reported rather than repaired, filtered or resampled.
No acceptance threshold is imposed; downstream usefulness is `NOT_MEASURED`.
The report does not alter task identities, labels or saved source metadata.
