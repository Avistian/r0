# Generate and inspect datasets

From the repository root, with the environment already installed:

```bash
python3 scripts/run_check.py python scripts/explore.py --out outputs/explorer --port 8765
```

Open the printed local address. The server generates only when you request it.
The command's `--out` and `--port` options are available in
`python scripts/explore.py --help`. For environment setup or deliberate environment
reuse, see [the README](../README.md#verification-environments).

## Start with a dataset

Choose a **Generator**, then **Generate dataset**. Inspect the **Dataset** tab's
distributions and row table. Charts can show a sampled subset; the saved archive
contains the full task. The page reports source and episode identities under
**Identity, saved location and run measurements**.

For fresh draws from the training generator, choose **Random — training sampler**.
Repeated successful **Generate dataset** clicks advance the task address;
**Next task** also advances it. The default is a small example source mixture,
not the final production mixture. Open **Training sampling settings** to paste
your actual training request. Shape, source sampling and observation settings
come from that request; the sidebar supplies seed, task address and execution
limits. No explorer-specific random family weights or acceptance filter are added.

Saved request presets instead expose **Preset generation settings**. For a
coverage plan, the task address selects a position in its actual quota schedule.
**Mixture selection and planned coverage** distinguishes proposed allocations
from accepted or training-consumed counts. A preview is not a training update.
Keep **Sampling receipt JSON** with **Training request JSON**: the latter is the
effective one-task request, not the complete multi-stratum plan.

For manual generation, choose a mechanism and edit **Total rows**, **Features**
and **Prediction task**. **Adjust generation settings** exposes seed, task ID,
context size and task controls. **Recipe and run limits** contains the full recipe,
device and resource bounds. Training presets disable unrelated manual shape
controls; edit their request JSON instead. **Advanced mechanism settings** is for
explicit mechanism construction, separate from previewing a training request.

## Generate observations and missing values

The **Observations and missingness** generator group exposes the repository's
saved observation requests directly. Choose **count observations** for count
features, **simulator mnar** for source-bound missingness, **sampled observations**
for per-task masking/severity draws, or **ordered observation** for an explicit
transformation sequence. Other choices cover imputation, confounding, query
shifts, support-fitted moments/targets, category censoring, target noise and
transforms, and the low/mild/hard realism examples. Their original requests are
preserved; edit them only through optional **Preset generation settings**.
Tree/forest observation presets remain in **Trees and forests**.

Generate, open **How it works**, then **Inspect observations**. The first table
shows final inputs and context labels. Expand **Diagnostic truth and pipeline
stages** to compare clean values, masks, category mappings and retained stages.
Ordered pipelines expose intermediate tables; older observation records retain
clean/final values and receipts, and explicitly report intermediate tables
unavailable. The missing-cell count describes the final table after imputation,
not the number of originally drawn masks.

Use **Replay or open saved data → Open saved dataset** to reopen the generated
archive. Reinspection preserves source identity, original rows and masks. These
small examples exercise generation and observation fidelity; their presence in
the picker does not establish a useful training mixture or downstream benefit.

## Choose a source tree or a compiled snapshot

The historical **soft oblique tree — compiled network snapshot** and **sampled
tree extension — compiled network snapshot** choices preserve their original
requests and archives. They retain a network, not the sampling receipt or unique
source tree topology. **Build generation graph** and **Evaluate response curve**
inspect the actual compiled network. **Inspect trees** and matched tree-component
responses correctly report source topology unavailable; weights are not reverse
engineered into guessed splits.

Choose **receipt backed soft tree — sampled source topology** for a guaranteed
soft-family draw through the existing tree-extension constructor. Its retained
receipt proves source gates and leaf models. **Inspect trees** shows probability
mass through both edges; matched component responses evaluate the exact compiled
member. **per task tree extension — sampled hard or soft, retained receipt** keeps
its original mixed family law. These alternatives sample new datasets; they do
not recover a missing receipt for an old archive.

**Inspection resource limits** is available for every generator selection. Caps
are explicit caller authorization; switching generators does not raise them.
For example, the retry source preset requires `working_bytes: 1073741824`; a large
TabForest tree may require `nodes: 4096`. Keep the other fields at their defaults
unless the retained source needs more. These are inspection/construction caps,
separate from generation time and output archive limits. Narrow response ranges
when exact split-neighbor probes exceed the grid bound; no probes are silently
removed.

Large row-owned forests show retained/shown totals and only the requested
original owners' trees. Large individual diagrams collapse off-path subtrees by
default; **Show full topology for large trees** expands them. Complete returned
nodes remain in tree JSON. Neither display choice changes the component evaluator.

## Inspect how it works

Open **How it works** after generating or opening a task.

- **Inspect trees** follows selected original row indices through retained trees.
  Choose **Retained tree** and **Highlight original row**, then select a node for
  thresholds, leaf values and occupancy. Read the displayed occupancy scope and
  input-channel meaning: a hidden node's input is not necessarily a dataset
  feature. Soft-tree occupancy represents probability mass. **Print tree** and
  **Download tree inspection** preserve the displayed evidence. Unsupported
  sources are reported rather than replaced with a fitted surrogate.
- **Inspect observations** displays up to 16 original rows and 32 feature columns.
  The learner-visible table includes context labels only; query labels are
  withheld. Open **Diagnostic truth and pipeline stages — not training input**
  for clean/final comparisons and retained intermediate tables. These are
  privileged diagnostics. Missing values read **Missing**. Final missingness
  counts are measured after imputation, while mask probabilities describe the
  retained masking process. Older pipelines may retain only clean/final buffers;
  unavailable intermediate stages are labelled explicitly.
- **Compare observation severity** loads the retained pipeline or a labelled
  mask-only alternative. Edit the optional controls, then compare on the same
  clean source without replacing your dataset. Current and alternative tables
  keep query labels hidden; clean truth is a separate diagnostic section.
  [The comparison guide](explorer-observation-comparison.md) explains MCAR, MAR,
  MNAR, counts, seeds and the downloadable record.
- **Run bounded context probes** compares simple learners with a constant
  baseline. The learning-curve backend uses training sizes 4, 8, 16 and 32,
  eight held-out context rows and two repeats with seed 0. Its forest has eight
  trees with depth capped at four. Read actual completed repeats and unavailable
  sizes; small contexts may not support the protocol. Older backends explicitly
  show a single-split fallback instead of a learning curve. The exact protocol,
  rows and results are downloadable.

Lower probe loss is better; positive improvement means lower loss than the
constant baseline on the same holdout. This can reveal simple predictability,
but high loss can also reflect noise or a poor learner match. There is no
automatic “hard enough” threshold, no task rejection and no mixture adjustment.
These diagnostics do not establish downstream foundation-model benefit or
performance against Mitra. Query labels are excluded from probe fitting and
scoring. Use broader held-out experiments before changing a training distribution.

## Compare a small seed sample

Expand **Compare datasets across seeds**, load your training request, and choose
one to four seeds. Generate the comparison to see every outcome, including
failures and constant or missing cases. Each successful task is saved separately;
your active dataset stays unchanged. Structural adjacency, context-probe losses
and realized shapes are shown separately. Use **Download exact seed comparison
JSON** to keep the requests, outcomes and archive paths together.

This is a small diagnostic sample, not proof of diversity or training usefulness.
The [seed comparison guide](explorer-seed-diversity.md) explains the limits,
metrics and replay workflow. For production online sampling, keep using the
[training-loop guide](generation-online.md).

## Learn with worked examples

In **How it works**, expand **Learn with small worked examples**. The first card
lets you evaluate a row through a stump and a depth-two tree. Try `x0 = 0.25`
and then `0.26`: equality goes left, and the repeated-split leaf remains
unreachable. These authored examples are separate from your current dataset.

The next cards show a probability-average versus hard-vote counterexample and
how 60/40 proposals become 30/40 accepted tasks. Expand each exercise for its
answer. Accepted shares use 70 as their denominator; per-source acceptance rates
use 60 and 40. Neither proves which tasks training consumed. These examples
explain semantics, rather than claiming that filtering improves training.

### Observations and interventions: generated comparisons

In the same learning panel, select **Generate worked comparisons**. This read-only
action creates tiny authored teaching cases without changing your active dataset.
The four cards distinguish a real zero from a masked/imputed zero, compare affine
then clip against the reverse order, show original versus current policy bounds
and retained hard clamps, and reuse a real independent GP target fit after surgery.

The first three answers are literal arithmetic: `[0, 0]` does not identify which
zero was imputed; the ordered maps give `3` and `5`; current/original reference
bounds give `4` and `2`; a later soft edit yields `[10, 4]` because the earlier
hard clamp remains active. The fixed-fit card displays its full original center
and scale, so its answer is checkable as `(6 - center) / scale`. Enter answers,
select **Check my answers**, and expand each card's explanation.

Learner tables show context labels and withhold query labels. The separate
**Diagnostic truth and reproducible records** view includes clean values,
query labels and complete generator records. It is not a training batch. Its
download contains complete `run_request_json` strings that retain ordered
observation controls, not just the clean source recipe. For example:

```python
import json
from pathlib import Path

from r0.modules import generation as g

packet = json.loads(Path("r0-learning-flows-diagnostic.json").read_text())
request = g.request_from_dict(json.loads(packet["cases"]["affine_clip"]["run_request_json"]))
outcome = g.run_generation(request, Path("lesson-affine-clip"))
assert outcome.completed == 1
```

The masks and constant sources are chosen to make the reasoning inspectable.
They are illustrative r0 examples, not paper sampling laws, a recommended
training distribution, or evidence that these generators improve a model.

## Save, reopen and train

Generation automatically writes an archive under the output directory.
**Download dataset** exports the complete replay bundle; **Recipe JSON** exports
the recipe separately. Diagnostic JSON downloads contain privileged information
and should not be used as predictor inputs.

To reopen the same saved arrays, expand **Replay or open saved data**, enter the
**Archive path within output folder** and **Saved task identifier**, then select
**Open saved dataset**. **Replay recipe** instead accepts the exported recipe
record for reproducible generation. Preserve the output directory and request
records if you need to resume a run.

For integration beyond the explorer, use the
[online training-loop guide](generation-online.md),
[coverage streams guide](generation-online-coverage.md) and
[saved campaign guide](generation-campaign-guide.md).
[Random preview details](explorer-random-training.md) explain replaying a downloaded
one-task training request through `OnlineDatasetStream`. Increasing its count
extends that source request; it does not reconstruct a complete coverage mixture.

## Inspect source rejection decisions

Open **Source rejection and returned-candidate diagnostics** under **How it
works**, then **Inspect retained decisions**. A task created through the training
sampler supplies its effective request automatically. For a reopened archive,
paste or load the original **Training request JSON** under **Original effective
request**. This request is validated against all retained attempts and the whole
returned task before diagnostics are disclosed; a different request is refused.

The table lists real decision reasons, retained columns and whether a frozen
filter record exists. **Privileged retained filter statistics and decision
policy** exposes recorded baseline/forest error, reliability p-value and OOB row
count. Legacy policy versions use all rows and may depend on query labels;
context-version policies use only context rows. Source acceptance does not prove
training usefulness. An exhausted final candidate is labeled **not accepted**.

The four charts compare the replayed first attempted candidate with the returned
candidate, using context rows only. These are whole-candidate retries, not row
filtering; the mechanisms, row draws and axis ranges may differ. If an original
feature was removed, its returned chart is explicitly unavailable rather than
filled with another feature. Other rejected arrays are not shown. Download the
report to retain request identity, candidate identities, decisions and scope.

The panel currently handles source-quality retry receipts. Plain tasks, TabICL
retry-specific records and aborted-run sidecars are explicitly unsupported here.
Inspection uses the supplied request's resource caps and runs synchronously,
outside the generation timeout. Uploading a request changes only the diagnostic
draft, never the active dataset or a training stream.

When inspecting a causal node, incoming edge labels show the ordered input spans
consumed by that node. `[0,2)` means channels0 and1; the next two-channel parent
occupies `[2,4)`. Native categories can display one category value while passing
several one-hot channels to descendants. The node details distinguish value,
encoded-state and score widths. Changing the mechanism draft hides retained
geometry until the linked edit is validated, so old widths are not presented as
proof that a new shape is valid.

Network block edges distinguish ordered concatenated input spans from projected
skip dimensions. A skip maps into the block output separately; it does not add
columns to the concatenated parent input. These labels describe declared geometry,
not activation strength or empirical importance.
