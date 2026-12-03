"use strict";
let gpRootControlFamily=null;
function gpRootSelectionActive(){return gpRootControlFamily===$("family").value;}
function clearGPRootCapabilities(){
  gpRootControlFamily=null;
  document.querySelectorAll('[data-gp-root-pending="true"]').forEach(button=>{
    button.disabled=false;button.dataset.unavailable="false";
    delete button.dataset.gpRootPending;button.removeAttribute("title");
  });
  document.querySelectorAll('.gp-root-pending-notice').forEach(note=>note.hidden=true);
  document.querySelectorAll('[data-gp-policy-profile="true"]').forEach(option=>{option.disabled=false;delete option.dataset.gpPolicyProfile;});
}
function pendingGPRootButton(id,message,notice=false){
  const button=$(id);button.disabled=true;button.dataset.unavailable="true";
  button.dataset.gpRootPending="true";button.title=message;
  if(notice){
    let note=$(id+"-gp-root-pending");
    if(!note){note=document.createElement("p");note.id=id+"-gp-root-pending";note.className="muted gp-root-pending-notice";if(id==="next")button.parentElement.after(note);else button.before(note);}
    note.hidden=false;note.textContent=message;
  }
}
function gpRootCapabilities(view){
  const recipe=view.recipe.recipe, sampled=recipe.version==="sampled-gp-root-policy-v1";
  if(!gpRootEnvelope(recipe) && !sampled)return;
  gpRootControlFamily=$("family").value;
  if(["gp-root-calibration-v1","gp-root-calibration-query-v1","gp-root-intervention-v1","sampled-gp-root-policy-v1"].includes(recipe.version))
    for(const id of ["rows","context","features","active","task-type","classes","difficulty"])
      pendingGPRootButton(id,"The retained GP archive requires unchanged graph and task geometry. Use an original GP-root construction to define a different task.");
  if(recipe.version==="gp-root-intervention-v1" || sampled){
    const message="Open the original GP source to create another change. Nested intervention editing remains pending; replay and inspection retain this result.";
    for(const id of ["next","gp-query-create","gp-root-load","mechanism-load","intervention-load","intervention-add","intervention-create","curve"])
      pendingGPRootButton(id,message,id==="intervention-load");
    $("intervention-controls").hidden=true;
    for(const id of ["policy-draft","policy-add-location","policy-create"])pendingGPRootButton(id,message);
    if(sampled)$("next").textContent="Fixed GP policy — replay only";
  }else{
    $("policy-profile").value="explicit-typed-policy-r0-v1";
    for(const option of $("policy-profile").options)if(option.value!=="explicit-typed-policy-r0-v1"){
      option.disabled=true;option.dataset.gpPolicyProfile="true";
    }
    typedPolicyFields();
    let note=$("gp-root-policy-notice");
    if(!note){note=document.createElement("p");note.id="gp-root-policy-notice";note.className="muted gp-root-pending-notice";$("policy-draft").before(note);}
    note.hidden=false;
    note.textContent="GP policy: use typed numerical, native-variable or converter addresses. Original-population bounds use the complete retained GP draw; independent bounds draw another GP population. Both preserve any original target calibration. Matched mode retains units; population mode uses a new keyed population. Saved policy results support fixed-identity replay, not Next or nested policy edits. Soft laws perturb declared parameters; they do not refit a source family.";
  }
  pendingGPRootButton("pair-create","Unavailable for GP-root datasets: generic task-only comparisons do not retain the GP population. Population-aware comparisons remain required pending integration.",true);

}

// Existing policy controls and saved comparison transport are shared with GP
// policies. Their fixed source identity must not use the generic Next path.
$("generate").addEventListener("click",event=>{
  if(current?.view?.recipe?.recipe?.version!=="sampled-gp-root-policy-v1" || !gpRootSelectionActive())return;
  event.stopImmediatePropagation();event.preventDefault();
  act("Replaying the retained sampled GP policy…",async()=>{
    if($("recipe").value!==pretty(current.view.recipe.recipe)||$("seed").value!==String(current.view.recipe.seed)||$("task-id").value!==String(current.view.recipe.task_id))throw new Error("GP policy replay requires its unchanged recipe, seed and task identifier. Reopen its source to sample another policy.");
    show(await request("gp_root_replay",limits()));
  });
},true);
$("family").addEventListener("change",()=>{
  if(!gpRootSelectionActive() || !current)return;
  // Returning from another generator restores the displayed archive's controls;
  // its source remains the active dataset until a new generation succeeds.
  $("recipe").value=pretty(current.view.recipe.recipe);
  gpRootCapabilities(current.view);
});
$("policy-activate").addEventListener("click",event=>{
  if(current?.intervention?.after?.recipe?.recipe?.version!=="sampled-gp-root-policy-v1")return;
  event.stopImmediatePropagation();event.preventDefault();
  act("Opening retained sampled GP policy result…",async()=>{
    const pair=current.intervention;
    show(await request("open",{archive:`${pair.path}/after.zip`,task_id:pair.after.recipe.task_id}));
  });
},true);
