# Source-qualified internal network observation components

This component advances P1.graph.02–.09 in issue #28. It constructs a bounded
channel catalog and an immutable selection receipt, with strict archive replay.
The versioned observation recipe now retains this receipt through the generation
dispatcher, task archives, traces and interventions. A guarded local workbench and shared notebook callback now expose these
workflows; actual hosted Colab verification remains required. The P1 source
profiles require equal-width sequential, single-expert blocks without gates or
skips. The implemented `r0-propagated-block-v1` extension supports variable widths
and all seven architecture families, as detailed below. No failed request enlarges layers,
resamples a network, substitutes a policy, or retries a selection.

## Source contracts

[TabPFN paper C.2.2](https://arxiv.org/html/2207.01848v6#A3.SS2) describes adjacent
ordered blocks of layer nodes. `p1-paper-block-r0-v1` implements within-layer
feature windows. Uniform selection across all admissible window starts, uniformly
permuted distinct internal targets outside that window, and exclusion of a forced
final target suffix are explicit r0 reconstruction choices, not claimed paper
hyperparameter laws. Its unrestricted selection and optional feature permutation
are separately requested alternatives to the adjacent ordered-block policy.

[Pinned TabPFN prior 778f0d0, lines 118–137](https://github.com/automl/tabpfn-v1-prior/blob/778f0d0eb10f35ca85964fbc27ecb8baee9146a4/tabpfn_prior/priors/mlp.py#L118-L137)
is a different policy. `p1-778f0d0-v1` excludes root causes and the first block's
output, corresponding to the source's first affine output, then concatenates the
remaining propagated block channels. Block selection draws a contiguous window
of feature-count plus output-count channels and permutes that window. Unrestricted
selection permutes all catalog indices except the final index. Both reserve the
first output-count slots for targets, even when final targets override those slots.
`preserved` sorts feature indices; `permuted` retains sampled order. This can select
a forced final target as a feature in block mode. The receipt's
`target_feature_overlap` reports that source behavior without silently filtering it.
The profile qualifies the observation policy, not all source generator settings:
a supplied block can have an activation, and its actual propagated state is used.

Selection uses injected NumPy generators and retained raw integer/permutation
draws. It reproduces these policy operations, not Python/Torch RNG bitstreams.
There is no inferred random law over feature count, output count, target mode,
feature order, or network widths. The caller supplies them explicitly.

## Public interface and custody

`NetworkObservationRequest` retains the full `NetworkRecipe` or
`NetworkInnovationRecipe`, selection controls, and raw limits.
`network_observation_catalog` maps each eligible `(block, channel)` to the actual
compiled propagated node, including post-block noise and activation placement.
It uses the same compiler as stochastic network generation; it does not relabel
an affine intermediate as a propagated output.

`sample_network_observations(request, rng=...)` returns
`SampledNetworkObservations`: the complete source request, catalog, ordered
feature/target indices, initial/final RNG snapshots, and all raw draws. Request
admission precedes RNG transaction/snapshot construction. Raw draw counts,
retained values, metadata, catalog size, source graph workspace and snapshot
reserves are bounded. Failed final receipt validation leaves the caller RNG
unchanged. Reopening requires exact fields, primitive types, catalog references,
raw laws/values and final state. Caller limits apply before replay allocations.

`network_observation_request_from_dict` and `network_observations_from_dict`
accept ordinary JSON-compatible objects or `dataclasses.asdict` output. Component
versions are `network-observation-request-v1` and
`sampled-network-observations-v1`. Existing recipe versions are unchanged.

`receipt.runtime(task)` explicitly materializes a `FunctionalCausalRecipe` with
selected channels as features and internal/final channels as targets. The supplied
task must have matching feature count and regression/classification output width.
The runtime supports existing generation, traces and recipe persistence, but its
archive alone contains the frozen graph, **not this construction receipt**. Retain
and reopen the component receipt separately for source selection provenance.
Use the versioned task envelope below to retain source selection custody.
The guarded workbench and shared callback delivery are described below.

## Pinned overlap materialization repair

A pinned final-target draw can select the same propagated channel as an observed
feature. Materialization now adds one explicit identity target node for each such
channel, retaining the selected feature and original receipt unchanged. The alias
copies that channel exactly and is a descendant of its original node; intervention
on the original state therefore flows to the alias. This preserves the source's
possible target leakage rather than filtering or resampling it. Generic graphs
still reject identical observed/target references. Alias matrices, channels and
working storage are admitted before construction. The task envelope exposes original references, overlap and derived aliases in
its mechanism card and original-row traces.


## Task envelope and intervention delivery

`NetworkObservationRecipe(task, observations)` stores the complete immutable
selection receipt and task controls. Its `network-observation-recipe-v1` JSON
contains no independently editable duplicate graph: nodes, observed references,
original targets and identity aliases are derived from the retained source and
selection. `recipe_from_dict`, `generate_task`, task ZIP save/reopen and
`explain_generation` preserve this record, exact seed/task IDs, raw construction
receipts and original row order (including repeated selected rows).

Admission counts full nested metadata and reserves retained/raw construction
storage, sampled network/hyperprior/statistics/root/prototype replay and compiled
graph emission before restoring any construction RNG. Caller limits cannot be
expanded by source-declared limits. Source geometry is previewed without replay;
strict component decoders then verify every retained draw and derived field.
The envelope does not resample selections or silently shrink a source's limits.

Causal comparisons accept the envelope as their original base. Hard state,
readout and both-location interventions and soft equation/root replacements use
the same compiled nodes and preserve the complete original receipt. For a target
alias, a readout-only change to its parent changes the captured feature but not
the downstream target; a state change propagates to the alias. Cards/traces keep
original and effective target references and explicitly report source target
leakage. The materialized runtime remains a generic functional graph; this does
not add native categorical observation semantics.

Exact replay applies at the same row shape for every admitted source. Existing
coordinate-root v1 laws consume whole coordinate arrays sequentially, so changing
the row count can shift later-coordinate RNG streams. The envelope preserves
these versioned semantics, frozen normalization and exact same-shape replay; it
does not claim universal prefix stability. A versioned prefix-stable extension
remains required where the broader specification calls for it.

The explicit r0 general profile below extends propagated-state selection to
variable-width and nonsequential/gated/skip architectures. Further source-qualified
selection laws, expert-internal/gate-logit policies and actual hosted Colab
verification remain required breadth.
The existing sequential profiles compose with sampled weights/hyperpriors,
internal innovations/importance, coordinate roots and prototype roots; they do
not silently substitute another architecture when a source is unsupported.


Saved envelope and envelope-based intervention traces validate complete task
identity, task type/classes/schema/origin, tensor shape/dtype/layout and values,
probability presence, splits, full mechanism metadata, recipe identity and
execution schema before slicing original rows. Implementation identity is bound
to the recipe. Historical library/platform strings, positive thread counts and
recognized CPU/CUDA provenance may differ from the current CPU replay environment;
exact saved tensor replay is still mandatory.

## Guarded workbench and shared notebook callback

The explorer's construction menu preserves the original 16 observation presets: both P1
policies with dense/individual-sparse/block-sparse sources, explicit alternative
selection/target/order combinations, sampled internal noise and importance,
source scalar weight laws with explicit equal widths, P1/P2 coordinate roots,
a frozen independent prototype bank and editable authored affine equations.
The dedicated controls edit policy, ordering and an exact separate selection
seed. Complete source, task adapter and raw-limit controls remain visible in JSON.
Restrictions are shown before construction: the P1 profiles accept equal-width
sequential single-expert layers without gates or skips. The additional 12 r0
general presets cover every standalone architecture with variable widths,
authored sparse gated multi-parent projected skips, combined post-block noise,
P1 mixed roots, independent prototype roots and independently sampled hidden
widths. The policy selector explicitly distinguishes the r0 extension from the
P1 profiles. Unsupported requests reject without widening, retrying or
substituting architectures.

Construction, frozen Next/replay, receipt-derived graph preparation, original-row
trace and observation draft validation use the bounded generation worker. The
original archive and accepted editor diagram survive invalid drafts and timeouts;
invalid editable text remains available for correction. Inspection displays the
source receipt, catalog selection, original target references and explicit overlap
aliases. Interventions address those compiled nodes. Saving graph edits creates
linked authored functional equations, retaining the original receipt in the before
archive; it does not invent sampled source provenance for the edited graph.
Local HTTP and notebook callbacks share the same session actions, including
save/reopen/export and decimal-string transport for IDs above 2^53. Local callback
verification is distinct from hosted Colab execution, which remains NOT_RUN.

Causal reference curves clamp every selected observed state/readout channel
simultaneously, fix hidden roots to the selected original row and choose zero or
original structural innovations. Target aliases propagate the original observed
clamp. Results are raw target readouts: target adapters, class probabilities and
conditional means are not implied. The original population shape fixes root and
innovation draws while query points vary. Means in structural noise laws remain
present in the zero-innovation reference.

The public `evaluate_observation_reference` validates the complete envelope and
admits original plus query populations before finite masks or source replay.
The guarded archive action additionally verifies the complete saved task,
including semantic metadata and tensors, before slicing an anchor row. Curve
JSON retains the complete original recipe, decimal-string task identity, source
selection and alias annotations. Invalid requests and worker timeouts preserve
the saved baseline. Local browser and shared callback delivery are covered;
hosted execution remains NOT_RUN. Broader architecture selection policies remain
required.

## General architecture observation extension

`r0-propagated-block-v1` is an explicit r0 selection law, not a reproduction of
P1's sequential equal-width source. It accepts all seven standalone families
and authored combinations: variable-width dense/sparse blocks, irregular ordered
multi-parent inputs, residual/projected skip paths and gated expert mixtures.
The two P1 profiles retain their sequential, equal-width, single-expert limits
and unchanged raw-draw consumption.

The extension catalog contains every block's **propagated output**, in block
order then channel order. A gated block contributes its mixed output, including
projected skips and any supported post-block innovations; individual expert
outputs, gate logits, root inputs and pre-noise intermediate values are not
catalog entries. Parent order and source node mapping remain exactly those of
the compiled frozen source. No architecture is simplified or resampled.

`block` selection chooses uniformly among all valid contiguous within-block
feature windows, weighted by the number of valid starts per block. Windows never
cross width boundaries. `unrestricted` selects from the concatenated catalog
without replacement. `internal` targets are selected without replacement from
channels not selected as features. `final` targets are the last requested
channels of the last block, excluded from feature candidates. Feature order is
either catalog order or its recorded permutation. Insufficient widths/capacity
reject without padding, retries or fallback. These are specified r0 laws; the
pinned source's excluded first block, reserved target slots and possible overlap
are confined to its existing profile.

The existing complete observation envelope retains architecture, selection raw
draws/snapshots, exact propagated catalog and original target mapping. Public
archive replay, selected-row traces, state/readout interventions and causal
references share these mappings. Source-specific noise placement restrictions
still apply: general gated/skip sources may use explicit post-block noise, while
pre-activation and pinned source noise retain their narrower accepted shapes.
Dedicated workbench presets and JSON controls expose this extension explicitly;
the same bounded callbacks support local notebooks. Frozen Next, receipt/graph
inspection, linked authored edits, exact-ID save/reopen/export and causal
references preserve the complete original envelope. Additional expert-internal
or gate-logit observation catalogs are not claimed.
