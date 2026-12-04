"use strict";
let rejectionView=null;
function resetRejectionView(){
 rejectionView=null;$("rejection-content").hidden=true;$("rejection-download").disabled=true;
 $("rejection-request").value=current?.training_request_json || "";
 $("rejection-column").value="0";
 $("rejection-status").textContent="Inspect retained source decisions. Saved archives require their original effective request.";
}
function invalidateRejectionView(){rejectionView=null;$("rejection-content").hidden=true;$("rejection-download").disabled=true;$("rejection-status").textContent="Diagnostic draft changed; inspect again to validate it.";}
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
$("rejection-load").onclick=()=>act("Validating source request, attempts and full task…",async()=>{
 const result=await request("rejection_view",{request_json:$("rejection-request").value,column:number("rejection-column")});
 rejectionView=result.rejection_view;
 const report=rejectionView;$("rejection-content").hidden=report.status!=="available";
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
});
$("rejection-download").onclick=()=>{if(rejectionView)download("rejection-diagnostics.json",new Blob([pretty(rejectionView)],{type:"application/json"}));};
