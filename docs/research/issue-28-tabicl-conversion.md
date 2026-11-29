# Retained TabICL table conversion

`sample_tabicl_conversion(inputs, scores, options, rng=...)` implements the
finite-table conversion order from the pinned TabICL converter: categorical
feature assignment, feature outlier handling and standardization, feature
permutation/scaling/padding, target outlier handling and standardization, and
optional class assignment and final label permutation.

The clean-room contract comes from
[`_reg2cls.py` at 9530bd6](https://github.com/soda-inria/tabicl/blob/9530bd65a7b806f6ad4f9f4335af745577e9d3cc/src/tabicl/prior/_reg2cls.py),
with active defaults from
[`_prior_config.py`](https://github.com/soda-inria/tabicl/blob/9530bd65a7b806f6ad4f9f4335af745577e9d3cc/src/tabicl/prior/_prior_config.py).
NumPy float64 arithmetic and one explicit NumPy stream are an adaptation of
upstream's Torch/Python draws; upstream bitwise identity is not claimed.
Inputs must be finite. Upstream NaN-aware behavior is not implemented here.

## Source choices and operational limits

`TabICLConversionOptions` requires `max_features`, the **already chosen** table
`classes` count (`0` for regression), and the group's `multiclass_type` (`value`
or `rank`). It supports balanced binary conversion, ordered-class probability,
categorical table probability, optional source category cap, feature scaling,
and both feature and final label permutation switches. Active source defaults
are used for optional switches. Regression retains normalized continuous targets
and draws no target classification gates.

Rank boundaries sample table rows with replacement. Value boundaries are
standard Gaussian draws. Labels count strict exceedances, so ties and unoccupied
classes remain meaningful. Occupied classes are compressed before permutation,
except singleton occupied sets are unchanged and consume no permutation draw.
The independent reversal gate still applies in the ordinary assigner. Balanced
binary uses a strict comparison to the lower median and skips ordinary boundary
and assigner-gate draws. Final class permutation remains optional.

Feature categorization has a table gate, one shared column probability, then
individual column gates. Its category count uses shape-one Gamma with scale ten,
rounding, and a minimum of two. `max_categories=None` represents the source's
uncapped setting. The separate `category_limit` is an operational guard:
exceeding it raises an error without clipping or redrawing the category count.
Feature categorical codes subsequently undergo the source's normalization.

The internal `sample_tabicl_class_count` helper supplies the table-owned
half-binary/half-uniform class law. It belongs **before mechanism construction**,
as specified in
[`_dataset.py` L650–658](https://github.com/soda-inria/tabicl/blob/9530bd65a7b806f6ad4f9f4335af745577e9d3cc/src/tabicl/prior/_dataset.py#L650-L658).
Its caller owns a raw-draw transaction. The conversion entry point does not
silently redraw the requested class count.

## Custody and remaining integration

The returned record retains a digest of both complete input matrices, all raw
conversion draws, initial/final snapshots, converted features and targets, and
options. `validate_replay(inputs, scores)` independently reconstructs it;
`tabicl_conversion_from_dict` checks the entire JSON record against reconstruction
under caller limits. Sampling rolls back the RNG on errors, including late
retained-record admission failure. Requested classes are not reduced to the
number of occupied labels.

This conversion component is now integrated through
[the converted MLP recipe](issue-28-tabicl-converted-mlp.md), which binds the group
mode and preserves source and conversion custody through generated tasks,
archives and inspection. The [fixed-shape fresh MLP constructor](issue-28-tabicl-addressed-mlp.md)
also retains table-owned class sampling before mechanism construction. Source constant-feature removal, split class-presence checks,
row-permutation repair and table retries are separate later dataset behaviors;
this component does not silently perform them. Causal MLP construction and the
complete MLP/tree mixture also remain unfinished.
