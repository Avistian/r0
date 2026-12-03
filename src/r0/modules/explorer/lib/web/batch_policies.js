"use strict";
const batchOriginalVersions=["actual-batch-graph-recipe-v1","actual-typed-batch-graph-recipe-v1"];
const batchResultVersions=["matched-batch-graph-intervention-v1","sampled-batch-intervention-policy-v1"];
let batchControlFamily=null, batchMetadata=null;
function plainBatchEnvelope(record){return record && Object.keys(record).sort().join(",")==="execution,recipe,seed,task_id";}
function batchRecipe(recipe){return [...batchOriginalVersions,...batchResultVersions].includes(recipe?.version);}
function releaseBatchControls(){
  document.querySelectorAll('[data-batch-disabled="true"]').forEach(control=>{control.disabled=false;control.dataset.unavailable="false";delete control.dataset.batchDisabled;});
}
function clearBatchControls(){$("policy-activate").hidden=false;releaseBatchControls();[...$("family").options].filter(o=>o.value==="retained-batch").forEach(o=>o.remove());batchControlFamily=null;batchMetadata=null;$("batch-policy-panel").hidden=true;}
function disableBatchControl(id){const control=$(id);if(!control)return;control.disabled=true;control.dataset.unavailable="true";control.dataset.batchDisabled="true";}
function batchNodeSelected(){
  const recipe=batchMetadata, typed=recipe.version===batchOriginalVersions[1], batch=recipe.batch;
  const plans=typed?batch.plan.mechanisms.nodes:batch.plan.nodes;
  const node=Number($("batch-node").value), width=plans[node]?.width || 0;
  const blocked=new Set();
  if(typed)for(const category of batch.categories)if(category.node===node)for(let i=category.fitted.converter.start;i<category.fitted.converter.stop;i++)blocked.add(i);
  $("batch-channel").replaceChildren(...Array.from({length:width},(_,i)=>i).filter(i=>!blocked.has(i)).map(i=>new Option(String(i),i)));
}
function batchView(view){
  const recipe=view.recipe.recipe;
  if(!batchRecipe(recipe) || !plainBatchEnvelope(view.recipe))return;
  if(![...$("family").options].some(o=>o.value==="retained-batch"))$("family").add(new Option("Retained fitted batch (fixed replay)","retained-batch"));
  $("family").value="retained-batch";batchControlFamily="retained-batch";
  for(const id of ["rows","features","task-type"])$(id).closest("label").hidden=false;
  $("training-settings").hidden=true;$("construction-panel").hidden=true;
  $("recipe").closest("label").hidden=false;$("recipe").closest("details").querySelector("p").hidden=false;
  $("generator-note").textContent="Retained fitted batch: unchanged recipe and identity replay only.";
  $("batch-policy-panel").hidden=false;
  for(const id of ["next","rows","context","features","active","task-type","classes","difficulty","pair-create","mechanism-load","intervention-load","intervention-add","intervention-create","policy-draft","policy-add-location","policy-create"])disableBatchControl(id);
  const original=batchOriginalVersions.includes(recipe.version);
  $("batch-policy-editors").hidden=!original;
  $("batch-policy-notice").textContent=original?"Addresses below are retained source metadata. The bounded worker validates the complete original archive and every change before saving a comparison.":"Fixed comparison result: replay and inspect it, or reopen the original before.zip archive to create another comparison. Next and nested changes are unavailable.";
  $("batch-changes").value="[]";$("batch-addresses").value="[]";$("batch-function").value="";
  if(original){
    batchMetadata=recipe;
    const typed=recipe.version===batchOriginalVersions[1],batch=recipe.batch;
    const plans=typed?batch.plan.mechanisms.nodes:batch.plan.nodes;
    const targets=new Set((typed?batch.plan.layout.spans[1]:batch.request.target).map(a=>a[0]));
    $("batch-node").replaceChildren(...plans.map((node,i)=>{const option=new Option(`Node ${i} · ${node.width} channels${targets.has(i)?" · target (unavailable)":""}`,i);option.disabled=targets.has(i);return option;}));
    const first=[...$("batch-node").options].find(o=>!o.disabled);if(first)$("batch-node").value=first.value;
    batchNodeSelected();
  }
  batchReceipt();
}
function batchReceipt(){
  const after=current?.intervention?.after?.recipe?.recipe;
  $("batch-open-result").hidden=!batchResultVersions.includes(after?.version);
  $("policy-activate").hidden=batchResultVersions.includes(after?.version);
  const recipe=after?.version==="sampled-batch-intervention-policy-v1"?after:current?.view?.recipe?.recipe;
  $("batch-receipt").textContent=recipe?.version==="sampled-batch-intervention-policy-v1"?pretty({selected:recipe.selected,bounds:recipe.bounds,interventions:recipe.interventions,initial:recipe.initial,final:recipe.final,raw:recipe.raw}):"No sampled policy receipt for this comparison.";
}
function batchAddress(){if(!$("batch-channel").value)throw new Error("This node has no supported numerical channels.");return {node:number("batch-node"),channels:[number("batch-channel")],location:$("batch-location").value};}
$("batch-node").onchange=batchNodeSelected;
$("batch-add-change").onclick=()=>act("Adding batch hard change…",async()=>{const changes=JSON.parse($("batch-changes").value);changes.push({...batchAddress(),values:[number("batch-value")],category:null,version:"hard-causal-intervention-v1"});$("batch-changes").value=pretty(changes);});
$("batch-add-address").onclick=()=>act("Adding batch address…",async()=>{const addresses=JSON.parse($("batch-addresses").value);addresses.push(batchAddress());$("batch-addresses").value=pretty(addresses);});
$("batch-load-function").onclick=()=>act("Loading retained descendant function…",async()=>{const node=number("batch-node"), plans=batchMetadata.version===batchOriginalVersions[1]?batchMetadata.batch.plan.mechanisms.nodes:batchMetadata.batch.plan.nodes;if(!plans[node].parents.length)throw new Error("Root functions are not eligible for soft replacement.");$("batch-function").value=pretty(batchMetadata.batch.nodes[node].mechanism.function);});
$("batch-add-function").onclick=()=>act("Adding exported function change…",async()=>{const changes=JSON.parse($("batch-changes").value);changes.push({node:number("batch-node"),function:JSON.parse($("batch-function").value),noise_scale:null,noise_response:null,exogenous:null,version:"soft-causal-intervention-v1"});$("batch-changes").value=pretty(changes);});
async function batchCompare(action,data){current=await request(action,{...data,...limits()});interventionTrace=null;$("intervention-traces").hidden=true;showIntervention();batchReceipt();}
$("batch-create").onclick=()=>act("Saving matched batch comparison…",()=>batchCompare("intervene",{interventions_json:$("batch-changes").value,mode:"matched",population:1}));
$("batch-sample").onclick=()=>act("Sampling and saving batch policy…",()=>batchCompare("sample_intervention_policy",{policy_json:pretty({streams:[$("batch-selection-seed").value,$("batch-value-seed").value],locations:JSON.parse($("batch-addresses").value),[$("batch-selection").value]:number("batch-amount")})}));
$("batch-open-result").onclick=()=>act("Opening retained batch result…",async()=>{const pair=current.intervention;show(await request("open",{archive:`${pair.path}/after.zip`,task_id:pair.after.recipe.task_id}));});
$("generate").addEventListener("click",event=>{
  if(!plainBatchEnvelope(current?.view?.recipe)||!batchRecipe(current?.view?.recipe?.recipe)||batchControlFamily!==$("family").value)return;
  event.preventDefault();event.stopImmediatePropagation();
  act("Replaying retained batch…",async()=>{if($("recipe").value!==pretty(current.view.recipe.recipe)||$("seed").value!==String(current.view.recipe.seed)||$("task-id").value!==String(current.view.recipe.task_id))throw new Error("Batch replay requires unchanged recipe, seed and task ID.");show(await request("batch_replay",limits()));});
},true);
$("family").addEventListener("change",event=>{
  releaseBatchControls();
  if(batchControlFamily===$("family").value&&current){event.stopImmediatePropagation();fillControls(current.view.recipe.recipe);batchView(current.view);}
},true);
