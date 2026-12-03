"use strict";
let dualTargetView = null;
function resetDualTargetView() {
  dualTargetView = null;
  $("dual-target-content").hidden = true;
  $("dual-target-notice").textContent = "Fixed cutpoints only; no fitting or class balancing.";
  $("dual-target-boundaries").value = "";
  $("dual-target-rows").value = current?.view.total_rows > 1 ? "0,1" : "0";
}
function dualTargetControls() {
  const text = $("dual-target-boundaries").value.trim();
  const boundaries = text ? JSON.parse(text) : null;
  if (boundaries !== null && !Array.isArray(boundaries)) throw new Error("Cutpoints must be a JSON array.");
  return {boundaries, ...explorationLimits()};
}
$("dual-target-load").onclick = () => act("Replaying the original task and fixed-boundary mapping…", async () => {
  const indices = $("dual-target-rows").value.split(",").map(value => Number(value.trim()));
  const result = await request("dual_target_view", {indices, ...dualTargetControls()});
  dualTargetView = result.dual_target_view;
  const view = dualTargetView;
  $("dual-target-content").hidden = false;
  $("dual-target-notice").textContent = `${view.mode}. ${view.visibility}. Active dataset unchanged.`;
  $("dual-target-rule").textContent = `${view.rule}; equality goes to the upper class. Cutpoints are cast to ${view.target_dtype} before assignment. ${view.interval_rule}.`;
  table("dual-target-cutpoints", ["Cutpoint", "Declared exact value", "Effective dtype-cast value"], view.boundaries.map((value, i) => [i, JSON.stringify(value), String(view.effective_boundaries[i])]));
  table("dual-target-counts", ["Class index", "Class", "All original rows (diagnostic)"], view.classes.map((name, i) => [i, name, view.class_counts[i]]));
  table("dual-target-values", ["Original row", "Split", "Emitted regression target (exact)", "Class index", "Class"], view.rows.map((row, i) => [row, view.row_roles[i], JSON.stringify(view.regression_values[i]), view.class_indices[i], view.class_labels[i]]));
  $("dual-target-record").textContent = pretty(view);
});
$("dual-target-json").onclick = () => {if (dualTargetView) download("dual-target-diagnostic.json",new Blob([pretty(dualTargetView)],{type:"application/json"}));};
$("dual-target-export").onclick = () => act("Exporting the verified paired targets…", async () => {
  if (!dualTargetView) throw new Error("Inspect a paired mapping first.");
  const result = await request("dual_target_export", {boundaries:dualTargetView.boundaries, ...explorationLimits()});
  const bytes = Uint8Array.from(atob(result.data), character => character.charCodeAt(0));
  download(result.filename, new Blob([bytes], {type:result.mime}));
});
