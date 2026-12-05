"use strict";
var datasetFamilyComponents = {};
var datasetFamiliesInitialized = false;
const datasetFamilyDrafts = new Map();
var activeCatalogFamily = null;
function isDatasetFamily() { return $("family").value.startsWith("family:") || (activeCatalogFamily !== null && activeCatalogFamily === $("family").value); }
function familyCommonSettings(view = null) {
  if (view) {
    $("rows").value = view.total_rows;
    $("features").value = view.features.length;
    $("active").value = view.features.length;
    $("context").value = view.split_counts.context;
    $("task-type").value = view.task_type;
    $("classes").value = view.classes.length;
    const task = view.recipe.family_sampling?.policy.task;
    if (task) $("difficulty").value = view.task_type === "regression" ? task.noise_ratio : task.separation;
  }
  for (const id of ["rows","features","task-type"]) $(id).closest("label").hidden = false;
  for (const id of ["rows","features","task-type","classes","context"]) $(id).disabled = false;
  $("active").disabled = true;
  const mechanism = parseRecipeJSON($("family-mechanism").value);
  const controls = mechanism.construction?.controls;
  const source = controls?.topology === "per-task" ? controls.source : controls;
  $("difficulty").disabled = Boolean(mechanism.recipe || ["sampled-converted", "gamma-converted"].includes(source?.topology));
  $("family-settings").hidden = false;
  $("training-settings").hidden = true; $("construction-panel").hidden = true;
  $("recipe").closest("label").hidden = true;
  fillFamilyPriorControls();
  $("generator-note").textContent = "A family of fresh datasets. Shape bindings keep input and target dimensions consistent with your selected task. Next task samples new parameters.";
}
const otherFamilyChange = $("family").onchange;
$("family").onchange = () => {
  activeCatalogFamily = null;
  $("family-settings").hidden = !isDatasetFamily();
  if (!isDatasetFamily()) return otherFamilyChange();
  const key = $("family").value.slice(7), component = datasetFamilyComponents[key];
  $("family-mechanism").value = datasetFamilyDrafts.get($("family").value) || pretty(component.mechanism);
  $("family-laws").textContent = "Sampled: " + component.sampled.join("; ") + ". Fixed / missing default laws: " + component.fixed_or_missing_law.join("; ") + ". Shape sampling uses the existing TabICL laws with r0 task addressing.";
  if ($("task-type").value === "pending") $("task-type").value = "regression";
  familyCommonSettings();
};
$("family-mechanism").onchange = () => {
  datasetFamilyDrafts.set($("family").value, $("family-mechanism").value);
  fillFamilyPriorControls();
};
function familyGraphControls(mechanism) {
  const controls = mechanism.construction?.controls;
  const source = controls?.topology === "per-task" ? controls.source : controls;
  return source?.function_prior && source?.root_families ? source : null;
}
function fillFamilyPriorControls() {
  let source = null;
  try {source = familyGraphControls(parseRecipeJSON($("family-mechanism").value));} catch {}
  $("family-graph-priors").hidden = !source;
  if (!source) return;
  $("family-functions").value = source.function_prior.functions;
  $("family-roots").value = source.root_families.join(",");
  $("family-scope").value = source.mode || "meta";
  $("family-parents").value = source.composition?.source || "joint";
}
for (const id of ["family-functions","family-roots","family-scope","family-parents"]) {
  $(id).onchange = () => act("Updating composed priors…", async () => {
    const mechanism = parseRecipeJSON($("family-mechanism").value), source = familyGraphControls(mechanism);
    if (!source) throw new Error("This mechanism has a different prior contract; edit its controls below.");
    if (id === "family-functions") source.function_prior.functions = $(id).value;
    if (id === "family-roots") source.root_families = $(id).value.split(",").map(v => v.trim());
    if (id === "family-scope") source.mode = $(id).value;
    if (id === "family-parents") {
      if ($("family-parents").value === "joint") delete source.composition;
      else {
        if (source.pipeline_prior) throw new Error("This numerical pipeline does not support a parent-composition prior. Use a parent-composition family or an explicitly compatible converted graph.");
        source.composition = {source:$(id).value,mode:"sample",aggregation:"sample",version:"parent-composition-prior-v1"};
      }
    }
    $("family-mechanism").value = pretty(mechanism);
    $("family-mechanism").onchange();
  });
}
for (const id of ["rows","features","context","task-type","classes","difficulty"]) {
  const previous = $(id).onchange;
  $(id).onchange = () => {
    if (!isDatasetFamily()) return previous?.();
    if (["rows","features","context"].includes(id)) $("family-vary").checked = false;
    if (id === "task-type") {
      $("classes").value = $("task-type").value === "regression" ? 0 : $("task-type").value === "binary" ? 2 : 3;
      $("difficulty").value = $("task-type").value === "regression" ? 0 : 1;
      $("difficulty-label").firstChild.textContent = $("task-type").value === "regression" ? "Noise / signal" : "Class separation";
    }
    if (id === "rows") $("context").value = Math.max(1, Math.min(number("context"), number("rows") - 1));
  };
}
async function generateDatasetFamily() {
  const varying = $("family-vary").checked;
  const fraction = number("context") / number("rows");
  const shape = {
    min_features: varying ? number("family-min-features") : number("features"),
    max_features: varying ? number("family-max-features") : number("features"),
    min_seq_len: varying ? number("family-min-rows") : null,
    max_seq_len: varying ? number("family-max-rows") : number("rows"),
    min_train_size: varying ? number("family-min-context") : fraction,
    max_train_size: varying ? number("family-max-context") : fraction,
  };
  const configured = await request("family_request", {shape, task_type:$("task-type").value, classes:number("classes"), difficulty:$("difficulty").disabled ? ($("task-type").value === "regression" ? 0 : 1) : number("difficulty"), mechanism:parseRecipeJSON($("family-mechanism").value), ...limits()});
  const result = await request("generate_training", {request_json:configured.request_json, seed:$("seed").value, task_id:$("task-id").value, ...limits()});
  show(result);
  if (!$("view-mechanism").hidden) drawGenerationGraph((await request("graph", graphRequest())).graph);
}
request("family_catalog").then(result => {
  datasetFamilyComponents = result.components;
  refreshGeneratorCatalog();
}).catch(error => {$("status").className="error"; $("status").textContent=error.message;});
