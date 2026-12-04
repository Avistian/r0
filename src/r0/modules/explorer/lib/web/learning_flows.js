"use strict";
let learningFlowPacket = null;
function learningFlowRows(names) {
  return names.flatMap(([key, label]) => learningFlowPacket.cases[key].learner_rows.map(row => [label, row.index, row.role, ...row.inputs.map(v => v === null ? "missing" : v), row.mask.map(v => v ? "missing" : "present").join(" / "), row.label === null ? "withheld" : row.label]));
}
$("learn-flows-run").onclick = () => act("Generating small worked comparisons…", async () => {
  learningFlowPacket = (await request("learning_flows", {})).learning_flows;
  const columns = ["Case", "Original row", "Role", "x0", "x1", "Remaining mask", "Context label"];
  table("learn-mask-table", columns, learningFlowRows([["clean", "Clean"], ["masked", "Masked"], ["imputed", "Zero imputed"]]));
  table("learn-order-table", columns, learningFlowRows([["affine_clip", "Affine → clip"], ["clip_affine", "Clip → affine"]]));
  table("learn-basis-table", columns, learningFlowRows([["basis_current", "Current-basis clamp"], ["basis_origin", "Original-basis clamp"], ["clamp_then_soft", "Clamp → soft 10"]]));
  const fit = learningFlowPacket.fixed_fit;
  table("learn-fit-table", ["Diagnostic quantity", "Value"], [["Independent fit seed / task", `${fit.fit_seed} / ${fit.fit_task_id}`], ["Original center", String(fit.center)], ["Original scale", String(fit.scale)], ["Changed raw target", fit.raw_target], ["Changed calibrated target", String(fit.actual_target)], ["Query refit", "No"]]);
  $("learn-fit-solution").textContent = `(6 − ${fit.center}) / ${fit.scale} = ${fit.actual_target}. The actual generated target agrees with this calculation.`;
  $("learn-flow-truth-values").textContent = JSON.stringify(Object.fromEntries(Object.entries(learningFlowPacket.cases).map(([name, value]) => [name, value.diagnostic_truth])), null, 2);
  $("learn-flows-status").textContent = "Generated all four comparisons. Your active dataset is unchanged. Query labels remain withheld in learner tables.";
  $("learn-flows-check").disabled = false; $("learn-flows-download").disabled = false;
});
$("learn-flows-check").onclick = () => {
  if (!learningFlowPacket) return;
  for (const [name, expected, answer] of [["mask", "unknown", "Values alone cannot reveal which zero was imputed."], ["order", "ordered", "The two orders give 3 and 5."], ["basis", "basis", "Current gives 4; original gives 2, without resetting the parent."]]) {
    const correct = $("learn-" + name + "-answer").value === expected;
    $("learn-" + name + "-feedback").textContent = `${correct ? "Correct." : "Try again."} ${answer}`;
  }
  const text = $("learn-fit-answer").value, answer = Number(text);
  const fit = learningFlowPacket.fixed_fit;
  const expected = (6 - fit.center) / fit.scale;
  const correct = text.trim() && Number.isFinite(answer) && Math.abs(answer - expected) <= 1e-5;
  $("learn-fit-feedback").textContent = correct ? "Correct within 0.00001. The original fit is retained." : "Try again: use the original center and scale, not a query refit.";
};
$("learn-flows-download").onclick = () => {
  if (learningFlowPacket) download("r0-learning-flows-diagnostic.json", new Blob([JSON.stringify(learningFlowPacket, null, 2)], {type:"application/json"}));
};
