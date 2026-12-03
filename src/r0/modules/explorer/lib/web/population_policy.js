"use strict";
let populationPolicyFamily=null;
function populationPolicySelectionActive(){return populationPolicyFamily===$("family").value;}
function isSampledPopulationPolicy(recipe){return recipe?.version==="sampled-row-population-policy-r0-v1";}
function populationPolicyCapabilities(view){
  const recipe=view.recipe.recipe, sampled=isSampledPopulationPolicy(recipe);
  if(!isPopulationDAG(recipe)&&!sampled)return;
  populationPolicyFamily=$("family").value;
  let note=$("population-policy-notice");
  if(!note){note=document.createElement("p");note.id="population-policy-notice";note.className="muted gp-root-pending-notice";$("policy-draft").before(note);}
  note.hidden=false;
  note.textContent="Row-owned policy: bounds use the complete actual retained source, including query-derived forests. Matched mode retains those forests; population mode draws fresh forests with the declared population key. Target calibration stays fixed. Soft laws edit ordinary authored nodes only; editing a forest placeholder is refused, not a refit. Independent policy references and nested policies are unavailable.";
  if(sampled){
    for(const id of ["next","mechanism-load","intervention-load","intervention-add","intervention-create","policy-draft","policy-add-location","policy-create","population-dag-load","population-dag-apply","curve"])
      pendingGPRootButton(id,"Fixed row-population policy: replay and export are available. Reopen before.zip for another policy.");
    $("next").textContent="Fixed row policy · replay only";
    return;
  }
  $("policy-profile").value="explicit-typed-policy-r0-v1";
  for(const option of $("policy-profile").options)if(option.value!=="explicit-typed-policy-r0-v1"){
    option.disabled=true;option.dataset.gpPolicyProfile="true";
  }
  $("policy-lifecycle").value="source-reference-population";
  // Use the common capability reset so changing generators restores all options.
  for(const option of $("policy-lifecycle").options)if(option.value!=="source-reference-population"){
    option.disabled=true;option.dataset.gpPolicyProfile="true";
  }
  typedPolicyFields();
}
$("generate").addEventListener("click",event=>{
  if(!isSampledPopulationPolicy(current?.view?.recipe?.recipe)||!populationPolicySelectionActive())return;
  event.stopImmediatePropagation();event.preventDefault();
  act("Replaying the retained row-population policy…",async()=>{
    if($("recipe").value!==pretty(current.view.recipe.recipe)||$("seed").value!==String(current.view.recipe.seed)||$("task-id").value!==String(current.view.recipe.task_id))throw new Error("Replay requires the unchanged retained recipe and row identities. Reopen before.zip to sample another policy.");
    show(await request("population_dag_replay",limits()));
  });
},true);
$("family").addEventListener("change",()=>{
  if(!populationPolicySelectionActive()||!current)return;
  $("recipe").value=pretty(current.view.recipe.recipe);
  populationPolicyCapabilities(current.view);
});
