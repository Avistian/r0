"use strict";
let seedDiversity=null;
$("seed-diversity-load").onclick=()=>act("Loading training request…",async()=>{
 const raw=isTrainingSampler()?$("training-request").value:(await request("training_defaults")).request_json;
 $("seed-diversity-request").value=raw;
 $("seed-diversity-notice").textContent=isTrainingSampler()?"Loaded the selected training request, including its declared policies.":"Loaded the repository's tiny example mixture. Edit the exact request in Campaign request and limits.";
});
$("seed-diversity-run").onclick=()=>act("Generating the bounded seed comparison…",async()=>{
 const result=await request("seed_diversity",{request_json:$("seed-diversity-request").value,seeds:$("seed-diversity-seeds").value.split(",").map(v=>v.trim()),task_id:$("seed-diversity-position").value,max_seconds:Number($("seed-diversity-seconds").value),max_bytes:64*1024**2});
 const view=result.seed_diversity;seedDiversity=view;
 $("seed-diversity-output").hidden=false;
 $("seed-diversity-notice").textContent=`${view.completed} completed, ${view.failed} failed; ${view.cases.length} requested. Saved report: ${view.report_path}. ${view.meaning} ${view.sampling_effect}`;
 table("seed-diversity-summary",["Seed","Outcome","Realized family","Rows × features","Task / classes","Missing / cells","Constant or empty context features","Causal structures"],view.cases.map(c=>[c.seed,c.status,c.realized?.family??"Unavailable",c.realized?`${c.realized.rows} × ${c.realized.features}`:"Unavailable",c.realized?`${c.realized.task_type} / ${c.realized.classes}`:"Unavailable",c.realized?`${c.realized.missing_cells} / ${c.realized.total_cells}`:"Unavailable",c.realized?.context_constant_or_empty_features??"Unavailable",c.structure?.available?c.structure.graphs.map(g=>`${g.path}: ${g.nodes} nodes, ${g.edges} parent edges; ${g.adjacency_signature}`).join("; "):c.structure?.reason??"Unavailable"]));
 const losses=[];
 for(const c of view.cases){if(c.diagnostic?.status==="available")for(const [learner,values]of Object.entries(c.diagnostic.losses))losses.push([c.seed,learner,values.reduce((a,b)=>a+b,0)/values.length,values.length]);else losses.push([c.seed,c.diagnostic?.reason??c.error??"Unavailable","Unavailable","Unavailable"]);}
 table("seed-diversity-probes",["Seed","Learner / reason","Mean context holdout loss","Holdout rows"],losses);
 $("seed-diversity-cases").replaceChildren();
 for(const c of view.cases){const details=document.createElement("details"),label=document.createElement("summary"),note=document.createElement("p"),pre=document.createElement("pre");label.textContent=`Seed ${c.seed}: ${c.status} — exact request, resources and retained artifacts`;note.textContent=c.error||`Archive: ${c.archive}. Worker resource values are recorded, not estimated. Missing fields are unavailable.`;pre.textContent=pretty(c);details.append(label,note,pre);$("seed-diversity-cases").append(details);}
});
$("seed-diversity-download").onclick=()=>{if(seedDiversity)download("seed-comparison.json",new Blob([seedDiversity.report_json],{type:"application/json"}));};
