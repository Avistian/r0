"use strict";
let rejectionView=null;
function resetRejectionView(){
 clearRejectionCohort();
 rejectionView=null;$("rejection-content").hidden=true;$("rejection-download").disabled=true;
 $("rejection-request").value=current?.training_request_json || "";
 $("rejection-column").value="0";
 $("rejection-status").textContent="Inspect retained source decisions. Saved archives require their original effective request.";
}
function invalidateRejectionView(){clearRejectionCohort();rejectionView=null;$("rejection-content").hidden=true;$("rejection-download").disabled=true;$("rejection-status").textContent="Diagnostic draft changed; inspect again to validate it.";}
$("rejection-request").oninput=invalidateRejectionView;
$("rejection-column").oninput=invalidateRejectionView;
$("rejection-request-file").onchange=async()=>{
 const file=$("rejection-request-file").files[0];if(!file)return;
 if(file.size>2*1024**2){$("rejection-status").textContent="Request exceeds 2 MiB limit.";return;}
 const episode=current?.view?.episode_id, text=await file.text();
 if(current?.view?.episode_id!==episode)return;
 $("rejection-request").value=text;invalidateRejectionView();
};
function rejectionDistribution(id,summary,label){
 if(!summary){$(id).textContent="Original column removed from the accepted output; no replacement values inferred.";return;}
 if(summary.categories)categoryHistogram(id,summary.categories,summary.counts,label);
 else if(summary.observed===0)$(id).textContent="No observed values.";
 else histogram(id,summary,label);
}
function renderRejectionReport(report){
 $("rejection-download").dataset.unavailable=String(report.status!=="available");
 rejectionView=report;$("rejection-content").hidden=report.status!=="available";
 if(report.status!=="available"){$("rejection-status").textContent=report.reason;return;}
 $("rejection-status").textContent=report.accepted?`Accepted candidate returned after ${report.attempts.length} attempt(s).`:`EXHAUSTED: final candidate returned after ${report.attempts.length} rejected attempt(s); not accepted.`;
 $("rejection-scope").textContent=`Selection: ${report.selection_scope}. ${report.selection_training_boundary}. Charts use context rows only.`;
 table("rejection-attempts",["Attempt (0-based)","Decision reason","Returned","Candidate columns","Filter record"],report.attempts.map(a=>[a.attempt,a.reason,a.returned?"yes":"no",a.retained_columns.join(", "),a.filter_statistics?"retained; details below":"not assessed (structural gate or disabled)"]));
 const c=report.comparison;
 $("rejection-comparison").textContent=`${c.meaning} Original column ${c.original_column} maps to returned column ${c.returned_column===null?"removed":c.returned_column}. Returned disposition: ${c.returned_disposition}. Feature/target axes are independently scaled; compare tick values and counts.`;
 rejectionDistribution("rejection-first-feature",c.first_attempt.feature,"First candidate context feature");
 rejectionDistribution("rejection-final-feature",c.returned.feature,"Returned context feature");
 rejectionDistribution("rejection-first-target",c.first_attempt.target,"First candidate context targets");
 rejectionDistribution("rejection-final-target",c.returned.target,"Returned context targets");
 $("rejection-statistics").textContent=pretty({policy:report.policy,attempts:report.attempts});
 $("rejection-binding").textContent=pretty({request_sha256:report.request_sha256,episode_id:report.episode_id,source_task_id:report.source_task_id,comparison:c,qualification:report.qualification,limitations:report.limitations});
 $("rejection-download").disabled=false;
}
$("rejection-load").onclick=()=>act("Validating source request, attempts and full task…",async()=>{
 clearRejectionCohort();
 const result=await request("rejection_view",{request_json:$("rejection-request").value,column:number("rejection-column")});
 renderRejectionReport(result.rejection_view);
});
$("rejection-download").onclick=()=>{if(rejectionView)download("rejection-diagnostics.json",new Blob([pretty(rejectionView)],{type:"application/json"}));};

let rejectionCohort=null, rejectionCohortJSON=null;
function clearRejectionCohort(){rejectionCohort=null;rejectionCohortJSON=null;$("rejection-cohort-content").hidden=true;$("rejection-cohort-notice").textContent="";}
$("rejection-cohort-addresses").oninput=invalidateRejectionView;
function selectRejectionCohort(){
 const item=rejectionCohort?.entries[Number($("rejection-cohort-selected").value)];
 if(!item || item.status!=="available")return;
 $("rejection-cohort-selected-note").textContent=`Charts below: ${item.archive}, task ${item.task_id}. ${item.report.comparison.meaning}`;
 renderRejectionReport(item.report);
}
$("rejection-cohort-selected").onchange=selectRejectionCohort;
$("rejection-cohort-load").onclick=()=>act("Validating explicit saved cohort…",async()=>{
 clearRejectionCohort();rejectionView=null;$("rejection-content").hidden=true;$("rejection-download").disabled=true;$("rejection-download").dataset.unavailable="true";
 const result=await request("rejection_view",{request_json:$("rejection-request").value,column:number("rejection-column"),cohort:JSON.parse($("rejection-cohort-addresses").value)});
 rejectionCohort=result.rejection_cohort;rejectionCohortJSON=result.rejection_cohort_json;
 const v=rejectionCohort,t=v.tasks,a=v.attempts;
 $("rejection-cohort-notice").textContent=`${v.meaning} ${v.unsupported} First-context rows: ${v.rows.first_context}; returned-context rows: ${v.rows.returned_context}. ${v.rows.basis}.`;
 table("rejection-cohort-counts",["Measure","Count","Denominator","Scope"],[["Inspected tasks",t.inspected,t.requested,"Explicit requested tasks"],["Unavailable tasks",t.unavailable,t.requested,"Explicit requested tasks"],["Source-accepted returns",t.accepted,t.inspected,"Inspected tasks, not consumed"],["Exhausted returns",t.exhausted,t.inspected,"Inspected tasks, not accepted"],["Rejected attempts",a.rejected,a.total,"All retained attempts of inspected tasks"]]);
 table("rejection-cohort-tasks",["Archive","Task ID","Disposition","First context rows","Returned context rows","First candidate features","Returned features","Retained attempts / limitation"],v.entries.map(item=>{const r=item.report,c=r?.comparison;return[item.archive,item.task_id,r?(r.accepted?"accepted":"exhausted, not accepted"):"unavailable",c?.first_attempt.rows??"Unavailable",c?.returned.rows??"Unavailable",c?.first_attempt.features??"Unavailable",c?.returned.features??"Unavailable",r?r.attempts.length:item.reason];}));
 table("rejection-cohort-reasons",["Decision reason","Attempt count","All retained attempts"],Object.entries(a.reasons).map(([reason,count])=>[reason,count,a.total]));
 $("rejection-cohort-selected").replaceChildren(...v.entries.map((item,i)=>{const option=new Option(`${item.task_id} · ${item.archive}${item.status!=="available"?" · unavailable":""}`,i);option.disabled=item.status!=="available";return option;}));
 const first=v.entries.findIndex(item=>item.status==="available");
 if(first>=0){$("rejection-cohort-selected").value=String(first);selectRejectionCohort();}
 else $("rejection-cohort-selected-note").textContent="No authenticated task report is available. All failure reasons remain in the table.";
 $("rejection-cohort-content").hidden=false;
});
$("rejection-cohort-download").onclick=()=>{if(rejectionCohortJSON)download("rejection-cohort.json",new Blob([rejectionCohortJSON],{type:"application/json"}));};
