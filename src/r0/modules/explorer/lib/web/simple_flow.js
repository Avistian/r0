"use strict";
// Keep exploration panels mounted: switching views preserves inspection state.
for (const button of document.querySelectorAll("#explore-navigation button")) {
  button.onclick = () => {
    for (const candidate of document.querySelectorAll("#explore-navigation button")) {
      const selected = candidate === button;
      candidate.setAttribute("aria-pressed", String(selected));
      $("view-" + candidate.dataset.view).hidden = !selected;
    }
    if (button.dataset.view === "mechanism" && current && !generationGraph) $("graph").click();
  };
}

// A family switch is navigation, not a request to discard an edited recipe.
const familyDrafts = new Map();
$("generator").addEventListener("change", event => {
  // Saved/archive views can replace the displayed recipe without editing a draft.
  if (event.target !== $("family") && !isCatalogConstruction() && !isTrainingSampler()) familyDrafts.set($("family").value, $("recipe").value);
});
$("family").onchange = () => act("Loading generator settings…", async () => {
  const next = $("family").value;
  fillControls(parseRecipeJSON(familyDrafts.get(next) || pretty(examples[next])));
});

// Common shape changes keep dependent defaults valid; expert edits stay explicit.
$("rows").onchange = () => act("Updating dataset size…", async () => {
  const rows = number("rows");
  if (!Number.isInteger(rows) || rows < 16 || rows > 20000) throw new Error("Choose 16–20,000 rows.");
  const recipe = parseRecipe(), task = taskControls(recipe);
  const context = Math.max(1, Math.min(rows - 1, Math.round(rows * task.context_rows / task.rows)));
  updateRecipe("rows");
  $("context").value = context;
  updateRecipe("context");
});
$("features").onchange = () => act("Updating feature count…", async () => {
  const features = number("features");
  if (!Number.isInteger(features) || features < 1 || features > 256) throw new Error("Choose 1–256 features.");
  if (number("active") > features) {
    $("active").value = features;
    updateRecipe("active");
    $("features").value = features;
  }
  updateRecipe("features");
});
