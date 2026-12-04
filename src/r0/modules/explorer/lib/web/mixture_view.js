"use strict";
let mixtureViewJSON = null;
const mixtureCountLabels = {
  admitted_unique:"Unique runner admissions (not proof of execution)", committed:"Committed artifacts",
  accepted_by_source:"Source-accepted candidates", exhausted_by_source:"Source-exhausted candidates",
  unassessed:"Source acceptance unassessed", failed_unresolved:"Unresolved runner failures",
  pending:"Pending outcomes (not live queue)", checkpoint_recorded_consumed:"Checkpoint-recorded consumption"
};
function resetMixtureView() {
  mixtureViewJSON = null;
  $("mixture-view-content").hidden = true;
  $("mixture-view-notice").textContent = "Paste a coverage plan; add saved outcomes or a checkpoint only when available.";
  $("mixture-view-record").textContent = "";
}
function mixtureCountRows(counts, prefix = []) {
  return Object.entries(counts).map(([name, value]) => [...prefix, mixtureCountLabels[name] || name, value.count, value.denominator, value.denominator_basis, value.fraction === null ? "Unavailable (zero denominator)" : `${format(100 * value.fraction)}%`]);
}
$("mixture-view-load").onclick = () => act("Inspecting recorded mixture accounting…", async () => {
  resetMixtureView();
  const checkpoint = $("mixture-view-checkpoint").value.trim();
  const result = await request("mixture_view", {plan_json:$("mixture-view-plan").value, campaign_path:$("mixture-view-path").value.trim(), ...(checkpoint ? {online_state:JSON.parse(checkpoint)} : {})});
  const view = result.mixture_view;
  mixtureViewJSON = result.mixture_view_json;
  $("mixture-view-content").hidden = false;
  $("mixture-view-notice").textContent = `Plan ${view.plan_id} (${view.plan_version}). ${view.scope} ${view.meaning}`;
  table("mixture-view-planned", ["Stratum", "Planned candidates", "All planned candidates", "Planned share", "First global task ID"], view.planned.strata.map(item => [item.key, item.count, item.share.denominator, `${format(item.share.fraction * 100)}%`, item.start]));
  const columns = ["Measure", "Count", "Denominator", "Denominator scope", "Share"], saved = view.saved_campaign, online = view.online_checkpoint;
  $("mixture-view-saved-note").textContent = saved.available ? `${saved.status}. ${saved.snapshot}. ${saved.consumed.reason} Source acceptance does not establish training eligibility.` : saved.reason;
  table("mixture-view-saved", columns, saved.available ? mixtureCountRows(saved.counts) : []);
  table("mixture-view-attempts", ["Attempt accounting", "Count"], saved.available ? [
    ["Retained assessed source attempts", saved.attempts.recorded_source_attempts],
    ["Rejected source attempts (includes retries)", saved.attempts.recorded_source_rejected_attempts],
    ["Runner admission events", saved.attempts.runner_admission_events],
    ["Repeat runner admissions (not source retries)", saved.attempts.runner_repeat_admissions],
    ["Recorded runner failure events", saved.attempts.recorded_failure_events],
    ["Failed then committed candidates", saved.attempts.failed_then_committed]
  ] : []);
  $("mixture-view-online-note").textContent = online.available ? `Rank ${online.rank} of ${online.world_size}. ${online.basis} Schedule ${online.schedule_version}. Prefetch is excluded.` : online.reason;
  table("mixture-view-online", columns, online.available ? [...mixtureCountRows({"Acknowledged rank candidates":online.acknowledged, "Global scheduled prefix":online.scheduled_prefix}), ...mixtureCountRows(online.counts)] : []);
  $("mixture-view-unavailable").textContent = `Queued: unavailable — ${view.queued.reason} Cache hits: unavailable — ${view.cache.reason}`;
  const strata = [];
  if (saved.available) for (const item of saved.strata) strata.push(...mixtureCountRows(item.counts, ["Saved campaign", item.stratum]));
  if (online.available) for (const item of online.strata) strata.push(...mixtureCountRows(item.counts, ["Online checkpoint", item.stratum]));
  table("mixture-view-strata", ["Evidence", "Stratum", ...columns], strata);
  table("mixture-view-versions", ["Stratum", "Recipe", "Sampling profile", "Construction", "Source policy", "Source request"], view.declared_versions.map(item => [item.stratum, ...["recipe", "sampling_profile", "construction", "source_policy", "source_request"].map(key => item[key] ?? "Not declared")]));
  $("mixture-view-record").textContent = mixtureViewJSON;
});
$("mixture-view-download").onclick = () => {
  if (mixtureViewJSON) download("mixture-accounting.json", new Blob([mixtureViewJSON], {type:"application/json"}));
};

let mixtureComparisonJSON = null;
$("mixture-comparison-run").onclick=()=>act("Comparing declared quota allocations…",async()=>{
 mixtureComparisonJSON=null;
 $("mixture-comparison-table").replaceChildren();
 $("mixture-comparison-notice").textContent="";
 const result=await request("mixture_view",{plan_json:$("mixture-view-plan").value,comparison_plan_json:$("mixture-comparison-plan").value});
 const view=result.mixture_comparison;mixtureComparisonJSON=result.mixture_comparison_json;
 $("mixture-comparison-notice").textContent=`Before: ${view.before.planned.total} candidates; After: ${view.after.planned.total}. Positive share displacement: ${format(view.reallocated_share*100)} percentage points. ${view.meaning}`;
 table("mixture-comparison-table",["Stratum","Presence","Before quota","After quota","Quota change","Before share","After share","Share change (pp)","Source request changed"],view.strata.map(row=>[row.stratum,row.presence,row.before_count,row.after_count,row.count_delta,format(row.before_share*100)+"%",format(row.after_share*100)+"%",format(row.share_delta*100),row.presence!=="retained"?"Not comparable":row.request_changed?"Yes — inspect exact plans":"No"]));
});
$("mixture-comparison-download").onclick=()=>{if(mixtureComparisonJSON)download("mixture-plan-comparison.json",new Blob([mixtureComparisonJSON],{type:"application/json"}));};

let mixtureAdaptiveJSON=null;
$("mixture-adaptive-run").onclick=()=>act("Inspecting retained adaptive history…",async()=>{
 mixtureAdaptiveJSON=null;$("mixture-adaptive-content").hidden=true;$("mixture-adaptive-notice").textContent="";
 const paths=$("mixture-adaptive-paths").value.trim();
 const result=await request("mixture_view",{adaptive_state_json:$("mixture-adaptive-state").value,...(paths?{adaptive_source_paths:JSON.parse(paths)}:{})});
 const view=result.mixture_adaptive;mixtureAdaptiveJSON=result.mixture_adaptive_json;
 $("mixture-adaptive-notice").textContent=`${view.evidence.status==="verified_sealed_sources"?"Verified sealed sources":"Arithmetic only"}: ${view.evidence.meaning} ${view.meaning} State ${view.state_id}.`;
 const probabilityRows=[];
 for(const round of view.rounds)for(let i=0;i<view.probability_keys.length;i++){
   const key=view.probability_keys[i], quota=round.quotas.find(row=>row.stratum===key).count;
   probabilityRows.push([round.round,key,view.probabilities[round.round][i],quota,round.total,format(100*quota/round.total)+"%",round.start]);
 }
 table("mixture-adaptive-probabilities",["Round","Stratum","Exact probability","Quota","Round total","Quota share","Global start"],probabilityRows);
 const changes=[];
 for(const update of view.updates)for(const row of update.strata){const index=view.probability_keys.indexOf(row.stratum);changes.push([update.round,row.stratum,update.probability_deltas[index],row.before_count,row.after_count,row.count_delta,format(100*row.share_delta),format(100*update.reallocated_share)]);}
 table("mixture-adaptive-updates",["New round","Stratum","Exact probability change","Previous quota","Current quota","Quota change","Share change (pp)","Round positive displacement (pp)"],changes);
 table("mixture-adaptive-feedback",["Completed round","Stratum","Committed artifacts","Terminal failures","Terminal proposal denominator"],view.feedback.flatMap(round=>round.counts.map(row=>[round.round,row.stratum,row.committed,row.terminal_failed,row.terminal_proposals])));
 $("mixture-adaptive-record").textContent=mixtureAdaptiveJSON;$("mixture-adaptive-content").hidden=false;
});
$("mixture-adaptive-download").onclick=()=>{if(mixtureAdaptiveJSON)download("adaptive-policy-history.json",new Blob([mixtureAdaptiveJSON],{type:"application/json"}));};
