"use strict";
let lastTrainingAddress = null;
function isTrainingSampler() { return $("family").value === "training:random"; }
function trainingCommonSettings() {
  for (const id of ["rows","features","task-type"]) $(id).closest("label").hidden = true;
  for (const id of ["rows","context","features","active","task-type","classes","difficulty"]) $(id).disabled = true;
  $("generator-note").textContent = "Draw a fresh dataset using the training request. Shape, mechanism and task come from its sampler; seed and task ID make each draw reproducible.";
  $("training-settings").hidden = false;
  $("construction-panel").hidden = true;
  $("recipe").closest("label").hidden = true;
  $("recipe").closest("details").querySelector("p").hidden = true;
}
const nonTrainingFamilyChange = $("family").onchange;
$("family").onchange = () => {
  for (const id of ["rows","features","task-type"]) $(id).closest("label").hidden = isTrainingSampler();
  $("training-settings").hidden = !isTrainingSampler();
  $("construction-panel").hidden = isTrainingSampler();
  if (!isTrainingSampler()) return nonTrainingFamilyChange();
  act("Loading training sampler…", async () => {
    if (!$("training-request").value) {
      const defaults = await request("training_defaults");
      $("training-request").value = pretty(defaults.request);
    }
    trainingCommonSettings();
  });
};
async function generateTrainingSample() {
  const specification = $("training-request").value;
  const address = () => `${$("seed").value}/${$("task-id").value}/${specification}`;
  if (address() === lastTrainingAddress) $("task-id").value = String(BigInt($("task-id").value) + 1n);
  const result = await request("generate_training", {request_json:specification, seed:$("seed").value, task_id:$("task-id").value, ...limits()});
  lastTrainingAddress = address();
  show(result);
}
$("training-request-download").onclick = () => download("training-request.json", new Blob([current.training_request_json], {type:"application/json"}));

function trainingSourceCharts(view, feature, channel) {
  const f = view.features[feature], summary = f.summary;
  if (summary.categories) categoryHistogram("feature-hist", summary.categories, summary.counts, f.name);
  else histogram("feature-hist", summary, f.name);
  if (view.classes.length) categoryHistogram("target-hist", view.classes, view.classification.observed_counts, "Source labels");
  else histogram("target-hist", view.target, "Source target");
  scatter("signal-plot", view.rows.map(row => ({...row,x:row.inputs[feature],y:row.scores[Math.min(channel,row.scores.length-1)]})), f.name, "Retained source score");
  $("diagnostic-title").textContent="Observed training targets";
  $("diagnostic-note").textContent="Exact source targets; no additional filtering or relabeling. Missing class probabilities are not estimated.";
  scatter("diagnostic-plot", view.rows.map(row => ({...row,x:row.inputs[feature],y:row.target})), f.name, "Source target");
  table("table", ["Row","Split",...view.features.map(f=>f.name),"Target","Source score"], view.rows.slice(0,64).map(row=>[row.index,row.role,...row.display_inputs,row.target_label,row.scores[Math.min(channel,row.scores.length-1)]]));
}
