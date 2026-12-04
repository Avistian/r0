# Frozen Mitra generation inspection

`priors.explain_generation(task, row_indices)` now supports retained
`RealizedMitraRecipe` tasks. Previously these reached the ordinary causal graph
path and failed with `KeyError("version")` because the Mitra mechanism card has
a different schema.

The trace reports prediction inputs, internal frozen-ensemble scores, native
predictions and emitted targets. Regression, binary and multiclass DT,
ExtraTrees, RF and GBDT use the existing frozen split tables and combiner.
Internal classifier scores are not new task probability targets: the task
continues to emit hard native predictions. Feature categories and class order
come from the retained recipe. Tree routing uses the existing float32 convention.

Before returning a trace, inspection decodes the retained source under caller
resource limits, regenerates its task from frozen tables without fitting, and
compares every task field. This includes the whole table, split, schema, source
identity, mechanism and exact execution header, even when only one row is
requested. The existing 1–16 row and 32-column preview limits apply; composite
child selection is rejected because this source has no composite children.

Backend fitting is forbidden during inspection and archive reload in the
verification probes. This does not reconstruct a historical training process or
certify scientific paper-profile fidelity. No UI or explorer feature is added;
those remain in #126.
