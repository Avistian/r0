"use strict";
let lastTrainingAddress = null;
const trainingDrafts = new Map();
function isTrainingSampler() { return $("family").value === "training:random" || $("family").value.startsWith("request:"); }
function trainingCommonSettings() {
  for (const id of ["rows","features","task-type"]) $(id).closest("label").hidden = true;
  for (const id of ["rows","context","features","active","task-type","classes","difficulty"]) $(id).disabled = true;
  const preset = requestPresets[$("family").value.slice(8)];
  $("generator-note").textContent = preset
    ? "Generate this saved preset. Optional settings expose its complete request; seed and task ID make each dataset reproducible. " + (preset.inspection_note || "")
    : "Draw a fresh dataset using the training request. Shape, mechanism and task come from its sampler; seed and task ID make each draw reproducible.";
  $("training-settings").querySelector("summary").textContent = preset ? "Preset generation settings" : "Training sampling settings";
  $("training-settings").querySelector("p").textContent = preset
    ? `Source request: ${preset.source}. Original sampling and mechanism controls are retained. The explorer selects one task address and applies its execution limits.`
    : "Uses the shared online-training generator. The default is the repository’s small TabICL source mixture example, not a finalized production mixture. Paste your training RunRequest JSON to preview that exact sampler.";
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
    const key = $("family").value;
    if (!trainingDrafts.has(key)) {
      const preset = key.startsWith("request:")
        ? requestPresets[key.slice(8)] : await request("training_defaults");
      trainingDrafts.set(key, preset.request_json);
    }
    $("training-request").value = trainingDrafts.get(key);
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
  if (result.coverage_preview) $("task-id").value = String(result.coverage_preview.position);
}
$("training-request-download").onclick = () => download("training-request.json", new Blob([current.training_request_json], {type:"application/json"}));

function trainingSourceCharts(view, feature, channel) {
  const f = view.features[feature], summary = f.summary;
  if (summary.categories) categoryHistogram("feature-hist", summary.categories, summary.counts, f.name);
  else histogram("feature-hist", summary, f.name);
  if (view.classes.length) categoryHistogram("target-hist", view.classes, view.classification.observed_counts, "Source labels");
  else histogram("target-hist", view.target, "Source target");
  scatter("signal-plot", view.rows.map(row => ({...row,x:row.inputs[feature],y:row.scores[Math.min(channel,row.scores.length-1)]})), f.name, "Retained source score");
  const probabilities = view.classes.length && view.rows.every(row => row.probabilities !== null);
  $("diagnostic-title").textContent=probabilities ? `Probability of ${view.classes[channel]}` : "Observed source targets";
  $("diagnostic-note").textContent=probabilities ? "Probabilities supplied by the generator; no explorer estimates." : "Exact source targets; no additional filtering or relabeling. Missing class probabilities are not estimated.";
  scatter("diagnostic-plot", view.rows.map(row => ({...row,x:row.inputs[feature],y:probabilities ? row.probabilities[channel] : row.target})), f.name, probabilities ? "Source probability" : "Source target");
  table("table", ["Row","Split",...view.features.map(f=>f.name),"Target","Source score"], view.rows.slice(0,64).map(row=>[row.index,row.role,...row.display_inputs,row.target_label,row.scores[Math.min(channel,row.scores.length-1)]]));
}

$("training-request").onchange = () => trainingDrafts.set($("family").value, $("training-request").value);
request("request_presets").then(result => {
  requestPresets = result.presets;
  refreshGeneratorCatalog();
}).catch(error => {$("status").className="error"; $("status").textContent=error.message;});

$("sampling-receipt-download").onclick = () => download("sampling-receipt.json", new Blob([current.sampling_receipt_json], {type:"application/json"}));

function captureCoverageDraft() {
  if (!isTrainingSampler()) return null;
  try {
    if (JSON.parse($("training-request").value).version !== "coverage-plan-v1") return null;
    return {seed:$("seed").value, position:$("task-id").value};
  } catch { return null; }
}
function restoreCoverageDraft(result, draft) {
  if (!draft) return;
  $("seed").value = draft.seed;
  $("task-id").value = String(result.coverage_preview?.position ?? draft.position);
}
