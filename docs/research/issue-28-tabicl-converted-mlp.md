# Converted TabICL MLP dataset recipes

`convert_tabicl_scalar_mlp(source, options, rng=...)` now composes a retained
subgroup-bound scalar source with complete-table conversion. Its result can be
passed directly to `generate_task`, saved in a dataset ZIP, decoded through
`recipe_from_dict`, and inspected through `explain_generation`.

The output supports regression, binary and multiclass tasks. Its features are
the converted, normalized, optionally permuted/scaled/padded table. Its targets
are normalized regression values or the retained source class assignments.
Requested class vocabularies remain intact even when some labels are unoccupied.
No sigmoid/softmax or Bernoulli adapter replaces the source assignment law.
`probabilities` is `None`; `scores` deliberately retain the original scalar
source before conversion. Conversion-derived targets use the native-variable
origin. Feature schemas are continuous because the source normalizes categorical
codes along with other features.

The existing task carrier admits at most 256 padded features and 100 multiclass
labels. Larger conversion settings reject without clipping and restore the RNG.

The wrapper binds `multiclass_type` to the retained group switch. It validates
all source custody, conversion input identity and raw replay, combined retained
resource costs, and the padded output geometry. A failed enclosing construction
rolls back the conversion RNG. JSON and ZIP records retain the source, group and
subgroup controls, sampled innovations, first-table population, conversion
options, all conversion draws, converted values, and RNG snapshots.

Inspection validates the complete archived task against replay before tracing.
Source nodes have a distinct prefix, followed by converted input and target
nodes; source scalar errors and converted target errors are reported separately.
Only original table row indices may be inspected, including repeated selections.

This composition uses an **already selected table class count** in `options`.
The [fixed-shape addressed constructor](issue-28-tabicl-addressed-mlp.md) now
samples that count before fresh mechanism construction and retains logical
group/subgroup identities. Sampled shape laws, causal MLP geometry, complete tree
binding, the full MLP/tree mixture, constant-feature removal, split repair and
whole-table retry policies remain separate requirements. Conversion
remains a finite-input float64 adaptation; see
[the conversion contract](issue-28-tabicl-conversion.md) for exact qualifications.

The targeted tests exercise all three task types through generation, immutable
episode conversion, JSON and ZIP round trips, repeated-row inspection, wrong
identity rejection, feature/target tampering, and group-control mismatch rollback.
Full-check acceptance of the latest source remains pending. Hosted Colab and GPU
execution have not been run.
