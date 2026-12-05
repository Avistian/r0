"use strict";
let requestPresets = {};
const constructionPrefix = "construction:";
const constructionDrafts = new Map();
const catalogConstructionOrigins = new Map();
const shapeEditableTopologies = new Set(["explicit", "cauchy", "geometry", "attachment-geometry", "motif-geometry", "network", "network-authored", "native"]);
function isCatalogConstruction() { return $("family").value.startsWith(constructionPrefix); }
function selectedConstruction() { return $("family").value.slice(constructionPrefix.length); }
function catalogGroup(controls) {
  const topology = controls.topology || "";
  if (topology.includes("observation") || topology.includes("converted")) return "Transformed observations";
  if (topology.includes("network") || topology.includes("convolution")) return "Standalone networks";
  return "Causal graphs and compositions";
}
function refreshGeneratorCatalog() {
  if (!Object.keys(examples).length || !Object.keys(constructionExamples).length) return;
  const selected = $("family").value, groups = new Map();
  if (typeof datasetFamilyComponents !== "undefined") {
    const families = document.createElement("optgroup"); families.label = "Composable dataset families";
    for (const name of Object.keys(datasetFamilyComponents)) families.append(new Option(name, "family:" + name));
    groups.set(families.label, families);
  }
  const training = document.createElement("optgroup"); training.label = "Training sampler";
  training.append(new Option("Random — training sampler", "training:random"));
  groups.set(training.label, training);
  const basic = document.createElement("optgroup"); basic.label = "Functions and combinations";
  for (const name of Object.keys(examples)) basic.append(new Option(name, name));
  groups.set(basic.label, basic);
  for (const [name, controls] of Object.entries(constructionExamples)) {
    const label = catalogGroup(controls);
    if (!groups.has(label)) {const group = document.createElement("optgroup"); group.label = label; groups.set(label, group);}
    groups.get(label).append(new Option(name, constructionPrefix + name));
  }
  for (const [key, preset] of Object.entries(requestPresets)) {
    const label = preset.group || "Trees and forests";
    if (!groups.has(label)) {const group = document.createElement("optgroup"); group.label = label; groups.set(label, group);}
    groups.get(label).append(new Option(preset.label, "request:" + key));
  }
  $("family").replaceChildren(...groups.values());
  $("family").value = selected || Object.keys(examples)[0];
  if (typeof datasetFamilyComponents !== "undefined" && Object.keys(datasetFamilyComponents).length && !datasetFamiliesInitialized) {
    datasetFamiliesInitialized = true;
    if (!current) {$("family").value = "family:graph/lin"; $("family").onchange();}
  }
}
async function constructionCommonSettings() {
  const controls = parseRecipeJSON($("construction-controls").value);
  const raw = $("construction-controls").value;
  const metadata = await request("construction_task", {controls_json:raw});
  if ($("construction-controls").value !== raw) return;
  const task = metadata.task;
  if (!$('task-type').querySelector('option[value="pending"]')) {
    const option = new Option("Determined when generated", "pending");
    option.disabled = true; $("task-type").append(option);
  }
  const editable = Boolean(controls.task && shapeEditableTopologies.has(controls.topology));
  for (const [id, field] of Object.entries({rows:"rows",context:"context_rows",features:"features",active:"active_features","task-type":"task_type",classes:"classes"})) {
    $(id).value = task[field] ?? "";
    $(id).disabled = !(editable && ["rows","context"].includes(id));
  }
  if (metadata.family_mechanism) {
    $("difficulty").value = task.task_type === "regression" ? task.noise_ratio : task.separation;
    $("difficulty-label").firstChild.textContent = task.task_type === "regression" ? "Noise / signal" : "Class separation";
    activeCatalogFamily = $("family").value;
    $("family-mechanism").value = datasetFamilyDrafts.get(activeCatalogFamily) || pretty(metadata.family_mechanism);
    $("family-laws").textContent = "Original mechanism priors retained. Dimensions follow the task; per-task construction draws fresh parameters. Scalar controls without a declared prior remain fixed.";
    familyCommonSettings();
    return;
  }
  if (metadata.target_pending) {
    $("task-type").value = "pending"; $("classes").value = "";
    $("classes").placeholder = "Determined when generated";
  } else $("classes").placeholder = "";
  $("difficulty").disabled = true;
  $("difficulty").value = task.noise_ratio ?? "";
  $("generator-note").textContent = "This preset retains its feature geometry and target definition. Optional mechanism settings expose its source-specific controls.";
  $("recipe").closest("label").hidden = true;
  $("recipe").closest("details").querySelector("p").hidden = true;
}
async function selectCatalogConstruction() {
  activeCatalogFamily = null;
  const name = selectedConstruction();
  $("construction-family").value = name;
  originalConstructionChange();
  if (constructionDrafts.has(name)) {
    const controls = parseRecipeJSON(constructionDrafts.get(name));
    $("construction-controls").value = recipeJSONStringify(controls);
    fillInnovationControls(controls); fillConverterControls(controls);
  }
  selectXGBPopulationPreset(parseRecipeJSON($("construction-controls").value));
  await constructionCommonSettings();
}
function rememberConstruction() {
  constructionDrafts.set($("construction-family").value, $("construction-controls").value);
}
async function generateCatalogConstruction() {
  rememberConstruction();
  const result = await request("construct", {controls_json:$("construction-controls").value, construction_seed:$("construction-seed").value, seed:$("seed").value, task_id:$("task-id").value, ...limits()});
  catalogConstructionOrigins.set(JSON.stringify(result.view.recipe.recipe), $("family").value);
  show(result);
}
const originalFamilyChange = $("family").onchange;
$("family").onchange = () => {
  if (isCatalogConstruction()) return act("Loading generator preset…", async () => selectCatalogConstruction());
  $("recipe").closest("label").hidden = false;
  $("recipe").closest("details").querySelector("p").hidden = false;
  $("difficulty").disabled = false;
  $("generator-note").textContent = "";
  originalFamilyChange();
};
const originalConstructionChange = $("construction-family").onchange;
$("construction-family").onchange = () => {
  $("family").value = constructionPrefix + $("construction-family").value;
  act("Loading generator preset…", selectCatalogConstruction);
};
$("construction-panel").addEventListener("change", event => {
  if (event.target !== $("construction-family")) rememberConstruction();
});
for (const id of ["rows", "context"]) {
  const original = $(id).onchange;
  $(id).onchange = () => {
    if (!isCatalogConstruction()) return original();
    act("Updating preset size…", async () => {
      const controls = parseRecipeJSON($("construction-controls").value), task = controls.task;
      if (!task || !shapeEditableTopologies.has(controls.topology)) throw new Error("Use this preset's mechanism settings to change its population.");
      if (id === "rows") {
        const rows = number("rows");
        if (!Number.isInteger(rows) || rows < 16 || rows > 20000) throw new Error("Choose 16–20,000 rows.");
        task.context_rows = Math.max(1, Math.min(rows - 1, Math.round(rows * task.context_rows / task.rows)));
        task.rows = rows;
      } else {
        const context = number("context");
        if (!Number.isInteger(context) || context < 1 || context >= task.rows) throw new Error("Context rows must leave at least one query row.");
        task.context_rows = context;
      }
      $("construction-controls").value = recipeJSONStringify(controls);
      rememberConstruction(); await constructionCommonSettings();
    });
  };
}

$("construct").onclick = () => act("Constructing, generating and saving dataset…", async () => {
  $("family").value = constructionPrefix + $("construction-family").value;
  await generateCatalogConstruction();
});

refreshGeneratorCatalog();
