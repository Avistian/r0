# Channel edits and fixed calibration in the workbench API

This finite public-API witness covers `SPEC.I02.03` and `SPEC.I02.04`. It complements
the scalar readout/edit controls in `issue-28-readout-edit-numerics.md`.
It is not a browser run or a claim about every possible graph/editor combination.

`scripts/channel_calibration_walkthrough.py OUTPUT_DIRECTORY` runs actual
`ExplorerSession` requests, guarded generation, saved edits and `open_edit`.
The original network is `2*x0 + 3*x1 + .1`, with input channel 1 active. The edit
activates channel 0 and changes the underlying network to `4*x0 + 5*x1 + .1`.
The two cases explicitly choose `raw` or `recalibrate` behavior.

For both cases, the same seed/task ID preserves the actual 16-row input table while
the edited source identity changes. The raw case emits `4*x0 + .1`. Recalibration
reuses exactly the original independent 37-row population and both retained RNG
snapshots. An independent scalar calculation using `math.fsum` checks all full and
masked scores, means, standard deviations and the affine variance-matching law.
It does not call the production function evaluator to construct expected scores.

Saving the edit preserves the session baseline. A separate session reopens the
linked edit with the same card and baseline recipe. Public `load_group` reads both
retained archives and binds their actual tensors and identities to the independently
checked tasks. Generating a new frozen task
identity keeps the complete recipe and calibration record unchanged, while changing
the actual population and source identity. These are separate checks from editing
the mechanism under the same seed/task ID.

The compact executed receipt is
[`report.json`](examples/channel-calibration/report.json). Both cases pass; raw
archives, guarded-worker results and linked edit files are retained in the chosen
output directory. No training updates or cloud execution occur. Browser evidence is
explicitly `NOT_RUN`; this is workbench API evidence. Other nonlinear, categorical,
variable-width or combined edit lifecycles require their own witnesses.
