"use strict";
(() => {
const $ = id => document.getElementById(id);
const D = JSON.parse($("data").textContent);
const arms = ["control","rising"], colors = ["#4661aa","#00695e"];
const name = a => ({control:"Control",rising:"Rising","15k-36701":"15k · 36701","15k-36702":"15k · 36702"})[a];
const add = (a,k) => a.reduce((s,x)=>s+Number(x[k]),0);
const nf = (x,k=4) => (x === null || x === "" || x === undefined) ? "—" : Number(x).toLocaleString("en-US",{minimumFractionDigits:k,maximumFractionDigits:k});
const sign = (x,k=4) => (+x>0?"+":"")+nf(x,k);
const n = x => nf(x,0), ratio = x => nf(100*x,2)+"%";
const money = x => x == null ? "Pending" : "$"+nf(x,2);
const ci = r => "["+sign(r.lower)+", "+sign(r.upper)+"]";
const node = (tag,text,parent) => {
 const el = document.createElement(tag);
 if (text != null) el.textContent = text;
 parent.appendChild(el);
 return el;
};
function facts(id,items) {
 const el=$(id);
 el.replaceChildren();
 for(const [label,v] of items){
  const pair=node("div",null,el);
  node("dt",label,pair);
  node("dd",v,pair);
 }
}
function table(id,fields,rows){
 const holder=$(id);
 holder.replaceChildren();
 const wrap=node("div",null,holder);
 wrap.className="scroller";
 wrap.tabIndex=0;
 const t=node("table",null,wrap);
 const h=node("tr",null,node("thead",null,t));
 for(const label of fields)node("th",label,h).scope="col";
 const body=node("tbody",null,t);
 for(const row of rows){
  const line=node("tr",null,body);
  for(const field of row)node("td",field,line);
 }
}
function chart(id,series,title,fmtX,fmtY,active=null){
 const root=$(id);
 const width=Math.max(210,root.clientWidth), W=width, H=width<500?236:301;
 const left=width<460?59:82,right=W-22,top=16,bottom=H-35;
 root.setAttribute("viewBox","0 0 "+W+" "+H);
 root.setAttribute("aria-label", title);
 root.replaceChildren();
 const shape=(kind,props,parent=root,text=null)=>{
  const el=document.createElementNS("http://www.w3.org/2000/svg",kind);
  for(const [k,v] of Object.entries(props))el.setAttribute(k,v);
  if(text!=null)el.textContent=text;
  parent.appendChild(el);
  return el;
 };
 const all=series.flat(),xs=all.map(p=>p.x),ys=all.map(p=>p.y);
 let a=Math.min(...xs),b=Math.max(...xs),lo=Math.min(...ys),hi=Math.max(...ys);
 if(id==="shape")a=0;
 const span=hi-lo || 1;
 lo-=.06*span;hi+=.06*span;
 const x=v=>left+(right-left)*(v-a)/(b-a), y=v=>bottom-(bottom-top)*(v-lo)/(hi-lo);
 for(let i=0;i<5;i++){
  const t=lo+(hi-lo)*i/4;
  shape("line",{x1:left,y1:y(t),x2:right,y2:y(t),stroke:"#dbe1db"});
  shape("text",{x:left-7,y:y(t)+4,"text-anchor":"end"},root,fmtY(t,span));
 }
 const m=W<500?2:5;
 for(let i=0;i<=m;i++){
  const t=a+(b-a)*i/m;
  shape("text",{x:x(t),y:bottom+24,"text-anchor":i===m?"end":i?"middle":"start"},root,fmtX(t));
 }
 if(active!=null && active>=a){
  shape("line",{x1:x(active),x2:x(active),y1:top,y2:bottom,stroke:"#a7481e","stroke-dasharray":"3 3"});
 }
 series.forEach((s,j)=>{
  shape("polyline",{points:s.map(p=>x(p.x)+","+y(p.y)).join(" "),stroke:colors[j],"stroke-width":2,fill:"none"});
  for(const p of s){
   const el=shape("circle",{cx:x(p.x),cy:y(p.y),r:p.x===active?5:2.6,fill:colors[j]});
   shape("title",{},el,name(arms[j])+" · "+fmtX(p.x)+" · "+nf(p.y,5));
  }
 });
}
const pair = (a,t) => D.anchors.find(r=>r.arm===a && +r.tables===+t);
const grid=D.anchors.filter(r=>r.arm==="control").map(r=>+r.tables);
const change=(v,t="macro")=>D.differences.find(r=>r.earlier==="control"&&r.task===t&&+r.after===v);
const final=1000000, last=change(final);
const metrics={
 relative_loss:"Relative loss", binary_auc:"Binary AUC",multiclass_auc:"Multiclass AUC",
 binary_log_loss:"Binary log loss",multiclass_log_loss:"Multiclass log loss",
 binary_normalized_accuracy:"Binary normalized accuracy",multiclass_normalized_accuracy:"Multiclass normalized accuracy",
 regression_r2:"Regression R²", regression_relative_loss:"Regression relative RMSE",updates:"Optimizer updates"
};
for(const [k,v] of Object.entries(metrics))node("option",v,$("metric")).value=k;
let start=0,stage="A";
const mark=(id,val)=>$(id).querySelectorAll("button").forEach(b=>b.setAttribute("aria-pressed",b.value===String(val)));
const labelX=x=>x===final?"1M":x===0?"0":nf(x/1000, x%1000?1:0)+"k";
const ticks=(v,span)=>nf(v,span>50?0:span>1?2:span>.03?3:4);
function learning(){
 const k=$("metric").value,t=grid[+$("point").value];
 const low=k.includes("loss");
 $("direction").textContent=k==="updates"?"Count of optimizer steps":low?"Lower is better":"Higher is better";
 const series=arms.map(a=>D[a].reference.filter(r=>+r.tables>=start).map(r=>({x:+r.tables,y:+r[k]})));
 chart("trend",series,metrics[k]+" by applied tables",labelX,ticks,t);
 const [p,q]=arms.map(a=>pair(a,t));
 const delta=change(t);
 $("count").textContent=n(t)+" tables";
 const digits=k==="updates"?0:5;
 const lookup=new Map(D.rising.reference.map(r=>[+r.tables,r]));
 const exact=D.control.reference.filter(r=>lookup.has(+r.tables));
 table("count-table",["Tables","Control stage","Rising stage","Control · "+metrics[k],"Rising · "+metrics[k],"Rising − control"],exact.map(r=>{
   const other=lookup.get(+r.tables);
   return [n(r.tables),r.stage,other.stage,nf(r[k],digits),nf(other[k],digits),sign(+other[k]-r[k],digits)];
 }));
 facts("readout",[["Control",nf(p[k],digits)],["Rising",nf(q[k],digits)],["Rising − control",sign(q[k]-p[k],digits)],["Loss wins / ties / losses",delta.better+" / "+delta.tied+" / "+delta.worse]]);
 $("delta").textContent="Primary loss difference at "+n(t)+" tables was "+sign(delta.delta,6)+". The paired 95% interval was "+ci(delta)+".";
 mark("zoom",start);
}
$("metric").onchange=learning;
$("point").oninput=()=>{
 if(grid[+$("point").value]<start)start=0;
 learning();
};
$("zoom").onclick=e=>{
 if(!e.target.matches("button"))return;
 start=+e.target.value;
 if(grid[+$("point").value]<start)$("point").value=6;
 learning();
};
function spending(){
 const field=$("resource").value;
 const fmt=v=>field==="active_s"?nf(v/60,2)+" min":field==="worker_usd"?money(v):n(v);
 const bound=Math.min(...arms.map(a=>D[a].effort.at(-1)[field]));
 const share=+$("share").value;
 const cap=bound*(share/100);
 $("ceiling").textContent=share+"% · "+fmt(cap);
 const rows=arms.map(a=>{
   const i=D[a].effort.findLastIndex(r=>r[field]!==null && r[field]<=cap);
   const p=D[a].reference[i],used=D[a].effort[i][field];
   return [name(a),fmt(used),fmt(cap-used),n(p.tables),n(p.updates),nf(p.relative_loss,5),nf(p.binary_auc),nf(p.regression_r2)];
 });
 table("spending",["Run","Used","Gap","Tables","Updates","Loss ↓","Binary AUC ↑","R² ↑"],rows);
 $("effort-note").textContent={
   worker_usd:"This clock includes setup, saves, failed training attempts and time blocked on local reviews. Only finished jobs have a price. It excludes the separate checks, storage and differences between modeled and posted charges.",
   active_s:"This clock counts learner compute and exposed wait. It excludes setup, saving and validation.",
   cells:"One cell is a single predictor value. The total counts rows × predictors for the entire table, including the query rows.",
   rows:"Rows include labeled support examples and queries. A narrow table can have many rows while fitting a relatively large batch.",
   updates:"An update changes one of the two specialists. The batcher can combine several small batches into one update."
 }[field];
}
$("share").oninput=spending;
$("resource").onchange=spending;
spending();
function shapes(){
 mark("stage",stage);
 const k=$("size-field").value;
 const series=arms.map(a=>{
  const records = D[a].windows.filter(r=>r.stage===stage);
  const end = records.at(-1).end;
  return records.map(r=>({x:r.end/end,y:+r[k]}));
 });
 chart("shape",series,$("size-field").selectedOptions[0].textContent+", stage "+stage,
  x=>Math.round(x*100)+"%",k.includes("fraction")?ratio:ticks);
 $("size-note").textContent=arms.map((a,i)=>name(a)+" started at "+nf(series[i][0].y,3)+" and ended at "+nf(series[i].at(-1).y,3)+" across "+series[i].length+" windows.").join(" ");
}
$("stage").onclick=e=>{if(e.target.matches("button")){stage=e.target.value;shapes();}};
$("size-field").onchange=shapes;
const won=+last.delta<0;
const tied=+last.lower<=0&&+last.upper>=0;
$("status").textContent=arms.some(a=>D[a].summary.production==="HOLD")?"50M · Hold":"Review required";
$("reading").textContent=(Math.abs(+last.delta)<.000005?"Both runs had the same relative loss to five decimals at 4,096 labels. ":(won?"Rising":"Control")+" finished with "+nf(Math.abs(last.delta),5)+" lower relative loss at 4,096 labels. ")+(tied?"The paired interval includes zero, so the data leave the ordering uncertain.":"The paired dataset interval excludes zero.")+" Rising improved "+last.better+" of the 48 datasets and declined on "+last.worse+".";
facts("headline",[
 ["Control loss",nf(pair("control",final).relative_loss,5)],["Rising loss",nf(pair("rising",final).relative_loss,5)],
 ["Loss change",sign(last.delta,5)],["Shared feature tables",n(D.overlap[0].shared_features)]
]);
table("common",["Tables","Control","Rising","Change","95% interval","Control updates","Rising updates"],grid.map(t=>{
 const p=pair("control",t),q=pair("rising",t),r=change(t);
 return [n(t),nf(p.relative_loss,5),nf(q.relative_loss,5),sign(r.delta,5),ci(r),n(p.updates),n(q.updates)];
}));
table("references",["Checkpoint","Updates","Loss","Skill","Binary AUC","Multi AUC","R²","Minority recall","Constant splits¹"],D.anchors.filter(r=>r.tables===""||+r.tables===final).reverse().map(r=>[
 name(r.arm),n(r.updates),nf(r.relative_loss,5),nf(r.skill),nf(r.binary_auc),nf(r.multiclass_auc),nf(r.regression_r2),nf(r.minority_recall),r.constant_classifier_splits+" / 72"
]));
node("p","¹ Classification splits with a single predicted class. This can be reasonable for highly imbalanced data.",$("references")).className="caption";
function detail(){
 const first=$("earlier-arm").value;
 const fixed=first==="control";
 if(fixed)$("later-arm").value="rising";
 $("later-arm").options[1].disabled=fixed;
 const later=$("later-arm").value;
 const include=r=>r.earlier===first&&r.later===later;
 const loss=D.differences.filter(r=>include(r)&&+r.after===final);
 const metrics=D.metrics.filter(include);
 const rows=loss.map(r=>[r.task,"relative loss ↓",r.datasets,sign(r.delta,5),ci(r),r.better,r.tied,r.worse]);
 for(const r of metrics)rows.push([r.task,r.metric.replaceAll("_"," ")+(r.direction==="lower"?" ↓":" ↑"),r.datasets,sign(r.delta,5),ci(r),r.better,r.tied,r.worse]);
 table("detail",["Task","Reading","Datasets","Later − earlier","95% interval","Wins","Ties","Losses"],rows);
}
$("earlier-arm").onchange=detail;
$("later-arm").onchange=detail;
const limit=Math.max(.0000001,...D.datasets.map(r=>Math.abs(r.delta)));
for (const r of D.datasets.slice().sort((a,b)=>a.delta-b.delta)){
 const row=node("div",null,$("by-dataset"));
 node("label",r.task+" "+r.number,row);
 const bar=node("i",null,node("span",null,row));
 const pct=50*Math.abs(r.delta)/limit;
 bar.style.width=pct+"%";
 bar.style.marginLeft=(r.delta<0?50-pct:50)+"%";
 bar.style.background=r.delta<0?colors[1]:"#ab4a1f";
 node("b",sign(r.delta),row);
}
const stages=(key,fn)=>arms.flatMap(a=>D[a][key].map(r=>[name(a)+" · "+r.stage,...fn(r,a)]));
table("observed",["Run","Tables","Avg rows","Avg columns","Avg cells",">4,096",">25k",">50k","Width 512","Long + wide"],stages("dimensions",r=>[
 n(r.tables),nf(r.mean_rows,1),nf(r.mean_width,1),n(r.mean_cells),n(r.over_4096),n(r.over_25000),n(r.over_50000),n(r.width_512),n(r.long_wide)
]));
table("origins",["Run","Graph fits","Additional draws","Equal-weight","Refusals","Binary","Multi","Regression","Categorical"],stages("inventory",r=>[
 n(r.fits),n(r.additional),n(r.equal),n(r.refused),n(r.binary),n(r.multiclass),n(r.regression),n(r.categorical)
]));
const over=D.overlap[0];
$("distinct").textContent="Across the two trajectories, "+n(over.shared_addresses)+" source addresses recurred and "+n(over.shared_features)+" feature tables were identical. "+n(over.same_address_changed_features)+" shared addresses produced different features.";
const training=arms.flatMap(a=>["A","B","C"].flatMap(s=>["classification","regression"].map(t=>{
 const subset=D[a].training.filter(r=>r.task===t&&r.stage===s);
 const max=k=>Math.max(...subset.map(r=>+r[k]));
 return [name(a)+" · "+s,t,n(add(subset,"steps")),a==="control"?"—":n(add(subset,"damped_steps")),max("max_lr").toExponential(2),nf(max("max_loss"),3),nf(max("max_norm"),3),n(add(subset,"loss_spikes")),n(add(subset,"gradient_spikes"))];
})));
table("training",["Run","Specialist","Updates","Damped steps","Peak LR","Max loss","Max grad norm","Loss spikes","Grad spikes"],training);
const bounded=D.rising.bounded;
const affected=add(bounded,"bounded_queries");
$("bounded-note").textContent="The rising recipe bounded "+n(affected)+" of "+n(add(bounded,"queries"))+" regression query targets. The check used each input before bounding. We kept the largest affected example per worker invocation in private storage.";
table("bounded",["Rising stage","Regression tables","Tables affected","Queries affected","Raw max |z|","Raw tables above 1k"],D.rising.inventory.map(r=>{
 const reports=bounded.filter(t=>r.stage===t.stage);
 return [r.stage,n(r.regression),n(add(reports,"bounded_tables")),n(add(reports,"bounded_queries")),Math.max(...reports.map(t=>+t.max_abs_z)).toExponential(3),n(add(reports,"over_1k"))];
}));
function transfer(){
 const k=$("scope").value;
 const stages=["A","B","C"];
 table("transfer",["After stage","Tables seen","4,096 labels","10k labels","60k labels"],arms.flatMap(a=>stages.map(s=>{
  const rows=D[a].transfer.filter(r=>r.stage===s);
  const t=D[a].reference.filter(r=>r.stage===s).at(-1).tables;
  return [name(a)+" · "+s,n(t),...stages.map(v=>nf(rows.find(r=>r.scope===v)[k],6))];
 })));
 const caps=D.control.transfer.filter(r=>r.stage==="A").map(r=>r.datasets_at_cap+" at "+n(r.context_cap));
 $("caps").textContent="Datasets reaching the label cap include "+caps.join(", ")+".";
}
$("scope").onchange=transfer;
table("speed",["Run","Tables/s¹","Model MFU","Active MFU","Worker MFU","Wait","Queue seconds","Stalls >1s","Slowest stall"],stages("timings",r=>[
 nf(r.tps,1),ratio(r.compute_mfu),ratio(r.active_mfu),ratio(r.worker_mfu),ratio(r.wait_fraction),nf(r.queue_s,1),n(r.input_over_1s),nf(r.input_p100_s,3)+" s"
]));
node("p","¹ Tables per active second. Queue wait excludes the exposed copy time. Total wait includes it.",$("speed")).className="caption";
function supply(){
 const saved=+$("avoid").value;
 table("service",["Run","CPU share spent on refusals","Ideal tables/s","Wait floor","Demand at 30%","Demand at 50%","Supply MFU ceiling"],
 arms.flatMap(a=>D[a].supply.filter(r=>r.saved===saved).map(r=>[name(a)+" · "+r.stage,ratio(r.refusal_share),nf(r.capacity,1),ratio(r.wait_floor),nf(r.demand30,1),nf(r.demand50,1),ratio(r.supply_mfu)])));
}
showProbeScores({$, D, arms, name, n, nf, sign, table});
showProducerCosts({$, D, n, nf, ratio, add, table});
$("avoid").onchange=supply;
supply();
table("memory",["Run","Min batch","Max batch","Median GiB","Peak GiB","Reserved GiB","Fill","Host GiB²"],stages("timings",(r,a)=>{
 const windows=D[a].windows.filter(q=>q.stage===r.stage);
 const inRange=windows.reduce((s,w)=>s+w.batches*w.fill_fraction,0);
 return [n(r.min_batch),n(r.max_batch),nf(r.median_allocated_gib,2),nf(r.max_allocated_gib,2),nf(r.max_reserved_gib,2),ratio(inRange/add(windows,"batches")),nf(r.sampled_host_gib,1)];
}));
node("p","² Maximum sampled host memory. The GPU measurements refer to the training steps only.",$("memory")).className="caption";
table("bills",["Run","Posted training","Apps with hours","Worker model","Booked training","Checks¹","Staging¹","Reserved limit"],arms.map(a=>{
 const r=D[a],b=r.charges;
 return [name(a),money(b.posted),b.covered+" / "+b.jobs,money(r.summary.worker_modeled_usd),money(r.summary.reserved_usd),money(b.extra),money(b.staging),a==="control"?"$75":"$150"];
}));
$("as-of").textContent="¹ Checks and staging are separate posted items. The provider may revise all charges. Hourly cutoffs in UTC were "+arms.map(a=>D[a].charges.through.replace("T"," ").slice(0,16)).join(" and ")+". Bookings are limits. The three stopped attempts appear in the totals below. The projection uses successful jobs only and requires a complete billing period.";
table("all-bills",["Allowance","Cap","Reserved total","Unreserved","Posted total","Of which stopped"],arms.map(a=>{
 const x=D.campaign[a];
 return [name(a),money(x.cap),money(x.reserved),money(x.cap-x.reserved),money(x.posted),money(x.stopped)];
}));
table("swaps",["Pace","Allocation","A","B","C","Checks","Worker model","Bill est."],D.allocations.map(r=>[
 name(r.arm),name(r.allocation),...r.by_stage.map(money),n(r.checks),money(r.worker),money(r.posted_estimate)
]));
$("mix-price").textContent=arms.map(a=>{
 const list=D.allocations.filter(r=>r.arm===a);
 const delta=list.find(r=>r.allocation==="rising").worker-list.find(r=>r.allocation==="control").worker;
 return "At the "+a+" run’s speed, the larger share of B and C "+(delta>=0?"adds ":"saves ")+money(Math.abs(delta))+" in modeled worker time.";
}).join(" ");
function pricing(){
 const m=+$("efficiency").value, cap=+$("budget").value;
 const comments=[]; const ranges=[];
 const rows=arms.map(a=>{
  const q=D.costs.filter(r=>r.arm===a),cal=D[a].charges.ratio;
  const worker=add(q,"budgeted_worker_usd");
  const billed=cal===null?null:worker*cal;
  const compute=add(q,"at_"+m+"_usd");
  const ideal=add(q,"paper_supply_constrained"+(m===50?"_50":"")+"_usd");
  const needed=add(q,"paper_min_mfu_"+cap);
  const mark=x=>x<=cap?"fits":"exceeds";
  comments.push(name(a)+" at "+m+"% MFU "+mark(ideal)+" the "+money(cap)+" budget under ideal overlap. Its larger model would need at least "+ratio(needed)+" MFU from compute alone.");
  const trial=D.scenarios.find(v=>v.arm===a&&v.budget===cap&&v.efficiency===m/100);
  if(Math.abs(trial.overlap-ideal)>.001||Math.abs(trial.compute-compute)>.001)throw Error("different price clocks");
  const required=cal===null?"Pending":trial.break_even===null?"Over at 100%":ratio(trial.break_even);
  ranges.push([name(a),money(trial.overhead),nf(cal,3),money(trial.billed),required,
    trial.billed===null?"Pending":money(cap-trial.billed)]);
  return [name(a),money(add(q,"active_usd")),money(worker),money(billed),money(compute),money(add(q,"supply_floor_usd")),money(ideal)];
 });
 table("prices",["Schedule","Small active","Small worker","Small bill est.","Large compute","Supply floor","Large + supply"],rows);
 table("limits",["Large-model scenario","Extra worker time¹","Bill factor","Bill est.","MFU needed","Budget left"],ranges);
 table("affordable",["Small model","Tables","A","B","C","Fast checks","Bill est."],arms.map(a=>{
    const v=D.ceilings[a][cap];
    return v?[name(a),n(v.counts.reduce((x,y)=>x+y)),...v.counts.map(n),n(v.checks),money(v.bill)]:[name(a),"Pending","—","—","—","—","—"];
 }));
 $("implication").textContent=comments.join(" ");
}
$("budget").onchange=pricing;
$("efficiency").onchange=pricing;
learning();shapes();detail();transfer();pricing();
showAllocation({$,D,arms,name,n,nf,money,table});
if(D.delayed)showRamp({$,D,n,nf,money,ratio,node,facts,table});
window.addEventListener("resize",()=>{learning();shapes();});
})();
