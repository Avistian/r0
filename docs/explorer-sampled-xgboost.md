# Sampled XGBoost depth and estimator count

Choose **XGBoost sampled depth/count (pinned law)** or the explicit **r0 law** in
the generator picker. Generation samples the parameter prior, creates independent
synthetic fitting inputs/targets and fits an actual CPU histogram XGBoost model.
The small examples use 32 fitting rows and two inputs.

Optional sampled-fit controls load or apply a prior to the construction draft.
Applying a draft does not change the active fitted dataset. Pinned controls retain
the existing pinned depth/count law; custom rates/caps use the named r0 law.
Fixed/off controls restore a fixed fit plan. Per-node JSON remains available.

**Next task** generates new rows with the retained sampled fitted mechanism.
**Generate dataset** explicitly constructs and fits from the current draft. Replay
and opening a saved archive preserve the actual fitted model and parameter
receipt. The construction report exposes the parameter prior/raw draws, actual
fit plan, backend parameters and retained RNG receipts. Backend-internal random
draws are not claimed as captured.

This entry covers independent shared-vector fitting. It does not silently select
support-only, batch-refitted, ancestor or row-owned population lifecycles, and
it does not implement nested sampled policies. Those compositions remain tracked
separately by issue126.
