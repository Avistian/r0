# Retained fitted batch comparisons in Explorer

Start the local Explorer as described in [the guide](explorer-guide.md). Generate
an actual numerical or typed batch with the shared generation API, then enter its
saved group path and task identifier under **Open saved dataset**. This panel
operates on a completed `BatchGraphRecipe` or `TypedBatchGraphRecipe`; it does not
turn a fresh random task into a fitted batch.

Under **Edit & compare**, **Retained batch interventions** shows original node
metadata. Choose **Batch node**, **Numerical channel** and **Capture location**.
**Add batch hard change** appends the clamp to **Reviewed changes JSON**.
**Create matched batch comparison** validates the complete original archive and
saves a before/after pair without replacing the active baseline.

State changes affect descendants; readout-only changes affect the measurement.
State-and-readout changes affect both. Target nodes and categorical channel
clamps are unsupported. The worker refuses invalid addresses and overlapping
changes rather than dropping them.

For a soft edit, choose a descendant and expand **Explicit exported function
replacement**. **Load retained function** copies its actual frozen function.
Edit that JSON, select **Add batch function change**, and create the comparison.
Input/output geometry must stay unchanged. These are exported function edits;
original fit data and calibration remain retained. Source integrity replay may
reconstruct original fitting history. It is not a new fit on changed parents.

## Sample a policy

Use **Add batch policy address** for each numerical address, then expand
**Sample hard changes from original batch bounds**. Review the complete address
array. Choose **Exact node count** or **Fraction, rounded up**, and enter two
exact decimal stream seeds. **Sample batch hard policy** uses the backend's
selection/value law. The browser does not round large seeds through floating
point numbers.

Selection is over addressed eligible nodes. A selected node receives all its
addressed changes. Bounds come from the original full batch: final state for
state or state-and-readout changes, captured readout for readout-only changes.
Constant bounds are valid. The receipt exposes selected nodes, stage-specific
bounds, realized changes, and retained random-stream custody. It does not
measure training benefit or filter weak tasks.

Use the existing comparison plots, row traces and download controls to inspect
and export the saved pair. **Open batch comparison result** activates its after
archive. **Generate** then replays its exact source identity; **Next task** and
nested edits are unavailable. To create another comparison, reopen the saved
pair's `before.zip`. Selecting a different generator releases batch-specific
restrictions; returning to **Retained fitted batch (fixed replay)** restores the
active archive controls.

See the [matched backend lifecycle](matched-batch-interventions.md) and
[sampled policy contract](sampled-batch-policies.md). Hosted/GPU qualification,
fresh refitting, categorical clamps and arbitrary nested batch interventions
are not established by this UI slice.

Observed or otherwise wrapped outer task receipts are refused by this narrow
batch workflow before writes. The dedicated panel is hidden and does not capture
Generate for those records. Use the complete observation-aware workflow rather
than dropping its outer recipe, retained truth or missingness mask.
