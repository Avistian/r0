"use strict";
async function act(message, work) {
  if (busy) return;
  busy = true;
  $("status").className = "";
  $("status").textContent = message;
  document.querySelectorAll("button").forEach(button => button.disabled = true);
  const selectors = [$("family"), $("construction-family")];
  const disabled = selectors.map(select => select.disabled);
  selectors.forEach(select => select.disabled = true);
  try {
    const previous = current;
    await work();
    if (current && current !== previous && !$("view-mechanism").hidden && !generationGraph) {
      drawGenerationGraph((await request("graph", graphRequest())).graph);
    }
    $("status").textContent = "Ready.";
  } catch (error) {
    $("status").className = "error";
    $("status").textContent = error.message;
  } finally {
    busy = false;
    selectors.forEach((select, index) => select.disabled = disabled[index]);
    document.querySelectorAll("button").forEach(button => button.disabled = button.dataset.unavailable === "true");
  }
}
