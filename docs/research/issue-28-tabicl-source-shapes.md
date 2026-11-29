# Source-distributed table shapes

`sample_tabicl_shape(options, address)` records row count, context size and feature
count independently of generating table values. `TabICLShapeOptions` exposes the
pinned source knobs; `tabicl_shape_from_dict` checks values and RNG custody by
replay. Sequence records retain both unrounded and rounded sizes. Feature records
retain the subgroup draw and the effective upper bound.

The source reference is [SCMPrior's shape sampling](https://github.com/soda-inria/tabicl/blob/9530bd65a7b806f6ad4f9f4335af745577e9d3cc/src/tabicl/prior/_dataset.py#L191-L280).
Sequence draws belong to a logical batch, or to a group when `seq_len_per_gp` is
set. Feature counts belong to a subgroup. Integer/log row sampling, replay-small
branches, fractional/integer context selection, the row-dependent feature cap,
and independent ties-to-even rounding to the configured multiple are retained.
A missing minimum row count bypasses replay-small as in the source.

Shape streams use a new fixed-width address domain; existing family and scalar
streams stay unchanged. This is an explicit r0 RNG adaptation, not a claim of
Torch/Python random-state equivalence or source-global draw order.

Source outcomes remain visible even when rounding produces an invalid task
split. `record.carrier_task()` is the explicit operational admission boundary;
it rejects unsupported geometry without clipping or redrawing. The existing
carrier and tree backend have their own smaller limits. Sampling a scalar shape
record therefore does not prove that its full table can be generated within
resource limits. Campaign composition with these records remains integration
work; neither shape coverage nor production throughput is established here.
