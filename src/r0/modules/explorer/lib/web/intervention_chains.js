"use strict";
let chainDraftEpisode = null, chainControlFamily = null;
const ordinaryChainSources = new Set(["functional-causal-v1", "functional-causal-v2", "native-causal-v1", "native-vector-causal-v1", "converted-causal-v1"]);
function chainButton(id, enabled) {
  $(id).disabled = !enabled;
  $(id).dataset.unavailable = String(!enabled);
}
function clearChainCapabilities() {
  document.querySelectorAll('[data-chain-pending="true"]').forEach(button => {
    delete button.dataset.chainPending;
    button.removeAttribute("title");
    chainButton(button.id, true);
  });
  chainControlFamily = null;
}
function resetChainView() {
  chainDraftEpisode = null;
  $("chain-controls").hidden = true;
  $("chain-policy").value = "";
  const recipe = current?.view.recipe.recipe;
  const chained = recipe?.version === "intervention-chain-r0-v1";
  const supported = chained || ordinaryChainSources.has(recipe?.version);
  chainButton("chain-load", supported);
  for (const id of ["chain-replay", "chain-reset", "chain-download"]) chainButton(id, chained);
  $("chain-notice").textContent = supported
    ? `${chained ? recipe.steps.length : 0} retained policy steps. Each append is saved with its immediate parent and original source.`
    : "Nested policies need an ordinary causal graph. GP, population, sampled-graph and observation wrappers remain unsupported.";
  table("chain-steps", ["Order", "Sampling basis", "Selected nodes", "Immediate parent"],
    (chained ? recipe.steps : []).map((step, index) => [index + 1, step.basis, step.policy.selected.join(", "), step.parent_id]));
  chainControlFamily = chained ? $("family").value : null;
  if (chained) {
    for (const id of ["mechanism-load", "intervention-load", "policy-create", "pair-create", "curve", "graph", "tree-load", "difficulty-view-curve"]) {
      chainButton(id, false);
      $(id).dataset.chainPending = "true";
      $(id).title = "This inspector does not yet support retained chains. Use chain receipts, replay, or reset to the original graph.";
    }
    for (const id of ["rows", "context", "features", "active", "task-type", "classes", "difficulty"]) $(id).disabled = true;
    chainButton("next", false);
    $("next").dataset.chainPending = "true";
    $("next").textContent = "Retained chain — use replay below";
  }
}
$("chain-load").onclick = () => act("Preparing nested policy settings…", async () => {
  const result = await request("chain_controls", explorationLimits());
  $("chain-policy").value = result.chain_controls.policy_json;
  $("chain-controls").hidden = false;
  chainDraftEpisode = current.view.episode_id;
});
$("chain-append").onclick = () => act("Appending, replaying and saving the next policy step…", async () => {
  if (chainDraftEpisode !== current?.view.episode_id) throw new Error("Prepare policy settings for the displayed parent first.");
  const policy = $("chain-policy").value, basis = $("chain-basis").value;
  const result = await request("chain_append", {policy_json: policy, basis, ...limits()});
  show(result);
  $("chain-policy").value = policy;
  $("chain-basis").value = basis;
  $("chain-controls").hidden = false;
  chainDraftEpisode = current.view.episode_id;
});
$("chain-replay").onclick = () => act("Replaying the complete retained chain…", async () => show(await request("chain_replay", limits())));
$("chain-reset").onclick = () => act("Opening and saving the original graph…", async () => show(await request("chain_reset", limits())));
$("chain-download").onclick = () => {
  if (current?.view.recipe.recipe.version === "intervention-chain-r0-v1") download("intervention-chain-record.json", new Blob([current.recipe_json], {type:"application/json"}));
};
$("family").addEventListener("change", () => {
  if ($("next").dataset.chainPending === "true" && $("family").value !== chainControlFamily) {
    delete $("next").dataset.chainPending;
    chainButton("next", true);
    $("next").textContent = "Next task";
  } else if (chainControlFamily !== null && $("family").value === chainControlFamily && current?.view.recipe.recipe.version === "intervention-chain-r0-v1") {
    chainButton("next", false);
    $("next").dataset.chainPending = "true";
    $("next").textContent = "Retained chain — use replay below";
  }
});
