"use strict";
let observationComparison=null;
function resetObservationCompare() {
  observationComparison=null;
  $("observation-compare-result").hidden=true;
  $("observation-compare-document").value="";
  $("observation-compare-truth").open=false;
  $("observation-compare-notice").textContent="Load controls for the active dataset before comparing.";
}
function observationComparisonTable(id,view,side) {
  table(id,["Original row","Split",...side.columns.map(c=>`x${c}`),"Context label"],view.rows.map((r,i)=>[r,view.row_roles[i],...side.inputs[i].map(v=>v===null?"Missing":v),view.row_roles[i]==="context"?side.context_targets[i]:"Withheld"]));
}
$("observation-compare-prepare").onclick=()=>act("Loading observation controls…",async()=>{
  const result=await request("observation_compare",{draft:true,...explorationLimits()});
  const draft=result.observation_compare;
  $("observation-compare-document").value=pretty(draft.document);
  $("observation-compare-seed").value=draft.seed;
  $("observation-compare-notice").textContent=draft.notice;
});
$("observation-compare-mask").onclick=()=>{
  const mode=$("observation-compare-mode").value;
  $("observation-compare-document").value=pretty({mode,columns:[0],probability:mode==="mcar"?0.25:null,drivers:mode==="mar"?[1]:[],coefficients:mode==="mar"?[1]:[],intercept:0,slope:1,block_rows:1,version:"r0-missingness-plan-v1",censoring:null});
  $("observation-compare-notice").textContent="Draft replaced with mask-only alternative. No original transformation or imputation steps are copied.";
};
$("observation-compare-run").onclick=()=>act("Comparing the same retained source…",async()=>{
  const result=await request("observation_compare",{document:JSON.parse($("observation-compare-document").value),seed:$("observation-compare-seed").value,indices:$("observation-compare-rows").value.split(",").map(v=>Number(v.trim())),column_start:Number($("observation-compare-column").value),...explorationLimits()});
  const view=result.observation_compare;observationComparison=view;
  $("observation-compare-result").hidden=false;$("observation-compare-truth").open=false;
  $("observation-compare-notice").textContent=`Source ${view.source_episode_id}. Current ${view.before.episode_id}; alternative ${view.after.episode_id}. Active dataset unchanged.`;
  $("observation-compare-rng").textContent=view.rng_notice;
  $("observation-compare-count-note").textContent=view.counts_notice;
  for(const name of ["before","after"]) observationComparisonTable("observation-compare-"+name,view,view[name]);
  $("observation-compare-mapping").textContent=`Current: ${view.before.clean_comparison_notice} Alternative: ${view.after.clean_comparison_notice}`;
  table("observation-compare-counts",["Output","Feature","Missing / all rows","Finite changed / comparable"],[...view.before.counts.map(c=>["Current",c]),...view.after.counts.map(c=>["Alternative",c])].map(([label,c])=>[label,`x${c.column}`,`${c.missing} / ${c.rows}`,c.finite_changed===null?"Unavailable":`${c.finite_changed} / ${c.finite_comparable}`]));
  table("observation-compare-clean",["Original row",...view.privileged.clean_columns.map(c=>`Clean x${c}`),"Clean target (diagnostic)"],view.rows.map((r,i)=>[r,...view.privileged.clean_inputs[i],view.privileged.clean_targets[i]]));
  $("observation-compare-record").textContent=pretty({before_schema:view.before.schema,after_schema:view.after.schema,document:view.document,seed:view.seed,latent_driver_reused:view.privileged.latent_driver_reused});
});
$("observation-compare-download").onclick=()=>{if(observationComparison)download("observation-comparison.json",new Blob([pretty(observationComparison)],{type:"application/json"}));};
