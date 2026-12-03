"use strict";
let difficultyView = null;
function resetDifficultyView() {
  difficultyView = null;
  $("difficulty-view-content").hidden = true;
  $("difficulty-view-notice").textContent = "Bounded local probes only. Learning-curve support and exact protocol are reported by the active backend. No cloud models.";
  $("difficulty-view-scores").replaceChildren();
  $("difficulty-view-record").textContent = "";
}
$("difficulty-view-run").onclick = () => act("Comparing small learners on held-out context rows…", async () => {
  const result = await request("difficulty_view");
  difficultyView = result.difficulty_view;
  const view = difficultyView;
  $("difficulty-view-content").hidden = false;
  const curve = view.capability === "context_learning_curve";
  $("difficulty-view-notice").textContent = `${curve ? "Repeated context learning curve" : "Older backend: fixed-context fallback, no learning curve"}. Status: ${view.status}${view.reason ? ` (${view.reason})` : ""}. Query rows are excluded.`;
  $("difficulty-view-metric").textContent = view.metric;
  table("difficulty-view-scores", ["Learner", "Fit rows", "Holdout rows", "Repeats completed", "Loss ↓", "Improvement over constant ↑"], view.learners.map(learner => [learner.label, learner.fit_count, learner.holdout_count, curve ? `${learner.available_repeats}/${learner.requested_repeats}` : "1/1", learner.loss, learner.improvement_over_constant]));
  const omitted = view.probe?.unavailable_train_sizes || [];
  const failed = (view.probe?.folds || []).filter(fold => fold.status !== "available");
  $("difficulty-view-curve").textContent = curve ? `Requested training sizes: ${view.protocol.train_sizes.join(", ")}; ${view.protocol.validation_rows} validation rows per repeat. ${omitted.length ? `Unavailable sizes: ${omitted.join(", ")}. ` : ""}${failed.map(fold => `Size ${fold.train_size}, repeat ${fold.repeat + 1}: ${fold.reason}.`).join(" ")}` : view.learning_curve.reason;
  $("difficulty-view-reproducibility").textContent = `${view.reproducibility} Protocol ${view.protocol.version}. Source ${view.source_task_id}; episode ${view.episode_id}.`;
  $("difficulty-view-record").textContent = pretty(view);
});
$("difficulty-view-download").onclick = () => {
  if (difficultyView) download("context-probe-diagnostics.json", new Blob([pretty(difficultyView)], {type:"application/json"}));
};
