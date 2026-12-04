"use strict";
let observationView = null;
function resetObservationView() {
  observationView = null;
  $("observation-view-content").hidden = true;
  $("observation-view-diagnostics").open = false;
  $("observation-view-notice").textContent = "Select original rows, then inspect the retained observation pipeline.";
  $("observation-view-rows").value = current?.view.total_rows > 1 ? "0,1" : "0";
  $("observation-view-column").value = 0;
  for (const id of ["final", "schema", "mask-counts", "clean", "observed", "stage-list", "stages", "mask-plans", "masks", "probabilities", "driver", "record"]) $("observation-view-" + id).replaceChildren();
}
function observationRowTable(id, view, values, columns = view.columns, targets = null, contextOnly = false) {
  table(id, ["Original row", "Split", ...columns.map(column => `x${column}`), ...(targets ? [contextOnly ? "Context label" : "Target (diagnostic)"] : [])], view.rows.map((row, i) => [row, view.row_roles[i], ...values[i].map(value => value === null ? "Missing" : value), ...(targets ? [contextOnly && view.row_roles[i] !== "context" ? "Withheld" : targets[i] === null ? "Missing" : targets[i]] : [])]));
}
function renderObservationView(view) {
  $("observation-view-content").hidden = false;
  $("observation-view-diagnostics").open = false;
  $("observation-view-notice").textContent = `Original rows ${view.rows.join(", ")} of ${view.total_rows}; columns ${view.columns[0]}–${view.columns.at(-1)} of ${view.total_columns}. Source ${view.source_task_id}; episode ${view.episode_id}.`;
  observationRowTable("observation-view-final", view, view.learner_visible.inputs, view.columns, view.learner_visible.context_targets, true);
  table("observation-view-schema", ["Feature", "Type", "Category code → value"], view.schema.map(feature => [`x${feature.column}`, feature.declared ? feature.kind : `${feature.kind} (implicit)`, feature.categories.length ? feature.categories.map((value, i) => `${i} → ${value}`).join("; ") + (feature.categories_truncated ? `; … ${feature.category_count} total` : "") : "No category map"]));
  const mask = view.mask;
  $("observation-view-mask-summary").textContent = mask.available ? `${mask.final_missing_cells} / ${mask.total_cells} cells missing (${format(100 * mask.final_missing_fraction)}%). ${mask.counts_scope}` : mask.reason;
  $("observation-view-mask-counts").replaceChildren();
  if (mask.available) table("observation-view-mask-counts", ["Feature", "Missing rows", "Total rows"], mask.per_column.map(item => [`x${item.column}`, item.missing, item.rows]));
  $("observation-view-clean-note").textContent = view.clean_source.available ? "Validated retained source values before observation transforms." : view.clean_source.reason;
  $("observation-view-clean").replaceChildren();
  if (view.clean_source.available) observationRowTable("observation-view-clean", view, view.clean_source.inputs, view.columns, view.clean_source.targets.map(row => row[0]));
  observationRowTable("observation-view-observed", view, view.learner_visible.inputs, view.columns, view.privileged.observed_targets.map(row => row[0]));
  const stages = document.createElement("ol");
  for (const stage of view.stages) { const item = document.createElement("li"); item.textContent = stage.kind.replaceAll("_", " ").replaceAll("-", " "); stages.append(item); }
  $("observation-view-stage-list").replaceChildren(stages);
  if (!view.stages.length) $("observation-view-stage-list").textContent = "No observation steps retained.";
  const intermediate = view.intermediate_tables;
  $("observation-view-intermediate-note").textContent = intermediate.available ? intermediate.origin : intermediate.reason;
  $("observation-view-stages").replaceChildren();
  for (const [i, stage] of (intermediate.tables || []).entries()) {
    const section = document.createElement("details"), label = document.createElement("summary"), container = document.createElement("div");
    label.textContent = `Step ${stage.index + 1}: ${stage.kind.replaceAll("-", " ")}`;
    container.id = `observation-view-stage-${i}`; container.className = "graph-scroll";
    section.append(label, container); $("observation-view-stages").append(section);
    observationRowTable(container.id, view, stage.inputs, stage.columns, stage.targets?.map(row => row[0]));
  }
  $("observation-view-mask-plans").replaceChildren();
  if (mask.available) table("observation-view-mask-plans", ["Mask step", "Mechanism", "Columns", "Requested probability", "Additional controls"], mask.plans.map((receipt, i) => {
    if (!receipt.available) return [i + 1, "Unavailable", "—", "—", receipt.reason];
    const plan = receipt.value;
    return [i + 1, plan.mode || plan.kind || "See retained controls", (plan.columns || []).map(c => `x${c}`).join(", "), plan.probability ?? "See retained controls", Object.entries(plan).filter(([key]) => !["mode", "kind", "columns", "probability", "version"].includes(key)).map(([key, value]) => `${key.replaceAll("_", " ")}: ${JSON.stringify(value)}`).join("; ")];
  }));
  if (!mask.available || !mask.plans.length) $("observation-view-mask-plans").textContent = "No mask mechanism retained.";
  for (const name of ["masks", "probabilities", "driver"]) $("observation-view-" + name).replaceChildren();
  if (mask.available) observationRowTable("observation-view-masks", view, mask.selected_cells.map(row => row.map(value => value ? "Missing" : "Present")));
  if (view.privileged.mask_probabilities) observationRowTable("observation-view-probabilities", view, view.privileged.mask_probabilities);
  const driver = view.privileged.driver;
  $("observation-view-driver-note").textContent = driver?.available ? `Retained mask driver. Provenance: ${driver.provenance || "Not declared"}.` : driver?.reason || "No mask driver retained.";
  if (driver?.available) table("observation-view-driver", ["Original row", "Mask driver (diagnostic)"], view.rows.map((row, i) => [row, driver.values[i][0] === null ? "Missing" : driver.values[i][0]]));
  $("observation-view-record").textContent = pretty({provenance:view.provenance, stages:view.stages, intermediate_schemas:(intermediate.tables || []).map(stage => ({index:stage.index, schema_before:stage.schema_before, schema_after:stage.schema_after})), clean_schema:view.clean_source.schema, mask_plans:mask.plans});
}
$("observation-view-load").onclick = () => act("Validating observation stages and original rows…", async () => {
  const parts = $("observation-view-rows").value.split(",").map(value => value.trim()), indices = parts.map(Number);
  if (parts.some(value => !value) || indices.length > 16 || indices.some(value => !Number.isInteger(value) || value < 0) || new Set(indices).size !== indices.length) throw new Error("Choose 1–16 distinct original row indices, separated by commas.");
  const column_start = Number($("observation-view-column").value);
  if (!Number.isInteger(column_start) || column_start < 0) throw new Error("Choose a nonnegative first feature column.");
  const result = await request("observation_view", {indices, column_start, ...explorationLimits()});
  observationView = result.observation_view;
  renderObservationView(observationView);
});
$("observation-view-download").onclick = () => {
  if (observationView) download("observation-diagnostic-view.json", new Blob([pretty(observationView)], {type:"application/json"}));
};
