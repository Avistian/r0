"use strict";
function sampledXGBDraft() {
  const draft = JSON.parse($("construction-controls").value);
  if (!["xgboost-fitted", "sampled-xgboost-fitted"].includes(draft.topology)) throw new Error("Choose an independent XGBoost construction first.");
  return draft;
}
function sampledXGBProfileControls() {
  const profile = $("sampled-xgb-profile").value;
  for (const id of ["depth-rate", "count-rate", "depth-cap", "count-cap"]) $("sampled-xgb-"+id).disabled = profile !== "r0-capped-exponential-xgboost-v1";
  if (profile === "tabicl-pinned-depth-count-v1") {
    $("sampled-xgb-depth-rate").value = $("sampled-xgb-count-rate").value = 0.5;
    $("sampled-xgb-depth-cap").value = $("sampled-xgb-count-cap").value = 4;
  }
}
$("sampled-xgb-profile").onchange = sampledXGBProfileControls;
$("sampled-xgb-load").onclick = () => act("Loading retained draft controls…", async () => {
  const draft = sampledXGBDraft(), prior = draft.priors?.[0]?.prior;
  $("sampled-xgb-profile").value = prior?.profile || "fixed";
  if (prior) for (const [id, key] of Object.entries({"depth-rate":"depth_rate","count-rate":"count_rate","depth-cap":"depth_cap","count-cap":"count_cap"})) $("sampled-xgb-"+id).value = prior[key];
  sampledXGBProfileControls();
  $("sampled-xgb-notice").textContent = "Loaded first selected node. Applying sets this law on every selected fit node; per-node JSON stays editable. Active fitted models remain unchanged.";
});
$("sampled-xgb-apply").onclick = () => act("Updating the next construction draft…", async () => {
  const draft = sampledXGBDraft(), profile = $("sampled-xgb-profile").value;
  const selected = draft.topology === "xgboost-fitted" ? draft.fits.map(fit=>({node:fit.node,plan:fit.plan})) : draft.priors.map(item=>({node:item.node,plan:item.prior.base,prior:item.prior}));
  if (profile === "fixed") {
    draft.topology = "xgboost-fitted";
    draft.fits = selected.map(item=>({node:item.node,plan:item.plan})); delete draft.priors;
  } else {
    if (profile === "tabicl-pinned-depth-count-v1" && selected.some(item=>item.plan.objective !== "reg:squarederror")) throw new Error("The pinned law supports regression only; choose the r0 law for classifier fit plans.");
    const template = constructionExamples["XGBoost sampled depth/count (pinned law)"].priors[0].prior;
    draft.topology = "sampled-xgboost-fitted";
    draft.priors = selected.map(item=>({node:item.node,prior:{...(item.prior || template),base:item.plan,profile,depth_rate:number("sampled-xgb-depth-rate"),count_rate:number("sampled-xgb-count-rate"),depth_cap:number("sampled-xgb-depth-cap"),count_cap:number("sampled-xgb-count-cap")}})); delete draft.fits;
  }
  $("construction-controls").value = pretty(draft);
  if (typeof rememberConstruction === "function") rememberConstruction();
  $("sampled-xgb-notice").textContent = "Draft updated. Construct validates caller limits, samples parameters if enabled and fits actual models. Active dataset unchanged.";
});
sampledXGBProfileControls();
