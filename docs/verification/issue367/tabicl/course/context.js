(() => {
"use strict";
const by = id => document.getElementById(id);
const data = JSON.parse(by("data").textContent);
const {models, comparisons, context} = data.results;
const fmt = (x,k=5) => Number(x).toFixed(k).replace("-","−");
const change = (x,k=5) => (x > 0 ? "+" : "") + fmt(x,k);
const pct = n => fmt(100*n,2)+"%";
const keys = ["original","fixed","varied","released"];
const titles = {original:"Start",fixed:"Fixed",varied:"Varied",released:"Released"};
const colors = {original:"base",fixed:"fixed",varied:"varied",released:"official"};
const names = {varied_minus_fixed:"Varied − Fixed",fixed_minus_original:"Fixed − Start",varied_minus_original:"Varied − Start"};
const taskNames = ["binary","multiclass","regression"];
const count = x => x.toLocaleString("en-US");
const put = (id,text) => { by(id).textContent=text; };
const watch = (id,draw) => by(id).addEventListener("input",draw);
const line = arr => "<tr>" + arr.map(x=>"<td>"+x+"</td>").join("") + "</tr>";
const render = (id,rows) => { by(id).innerHTML=rows.map(line).join(""); };
function ladder(id,list) {
  by(id).innerHTML=list.map(([name,v,col]) =>
    "<span>"+name+"</span><div class='track "+col+"'><i style='width:"+100*v/.5+"%'></i></div><span class='num'>"+fmt(v)+"</span>"
  ).join("");
}
ladder("ladder",keys.map(k=>[k==="released"?"TabICLv2":titles[k],models[k].macro,colors[k]]));
const main = comparisons.varied_minus_fixed;
const fixed = comparisons.fixed_minus_original;
const varied = comparisons.varied_minus_original;
let choice = "original";
if (fixed.supported) choice="fixed";
if (varied.supported && (!fixed.supported || main.supported)) choice="varied";
put("recommend",choice==="original"?"Keep the 10,000-update starting model for now.":"Carry "+titles[choice]+" forward for further tests.");
put("verdict","Varied changed mean skill by "+change(main.gain)+" compared with Fixed. "+
 (main.supported?"It passed the paired decision rule.":main.gain<.005?"That change fell below the 0.005 minimum.":"The comparison fell short of the paired decision rule.")+
 " Compared with Start, the change was "+change(fixed.gain)+" for Fixed and "+change(varied.gain)+" for Varied.");
render("rankRows",keys.map(k=>{
 const r=data.rank[k].metrics;
 return [titles[k],fmt(r.ap,4),fmt(r.auc,4),pct(r.recall_at_k),pct(1-r.specificity_at_k)];
}));
render("cutoffRows",["original","released"].flatMap(k=>["default","target"].map(rule=>{
 const d=data.cutoffs[k];
 return [titles[k],rule==="target"?"1% target":"Default",pct(d[rule+"_recall"]),pct(d[rule+"_fpr"])];
})));
function thresholdRank(){
 const m=+by("majority").value;
 const n=Math.floor((m+1)/100);
 put("exampleCount",count(m));
 put("rankExample","With "+m+" withheld majority examples, take floor(("+m+" + 1) / 100) = "+n+". Use score number "+n+" from the top. Only a strictly higher score flags a case. At most "+(n-1)+" of the "+m+" examples exceed that cutoff.");
}
watch("majority",thresholdRank);thresholdRank();
put("rankConclusion","With the same number of reviews, Released finds "+fmt(100*(data.rank.released.metrics.recall_at_k-data.rank.original.metrics.recall_at_k),1)+" percentage points more minority cases than Start. Adjusting a cutoff alone leaves their ordering unchanged.");
function partitions() {
 const chosen=+by("window").value, n=+by("budget").value;
 const all=Array.from({length:4},(_,j)=>j);
 const selected=all.filter(j=>(j-chosen+4)%4<n);
 by("partitions").innerHTML=all.map(j=>"<div><small>Window "+(j+1)+"</small><b class='"+(selected.includes(j)?"seen":"")+"'>"+
 (selected.includes(j)?"768 labels":"Unused labels")+"</b><em class='"+(j===chosen?"ask":"")+"'>"+
 (j===chosen?"256 queries":"Unused queries")+"</em></div>").join("");
 put("selection","Use "+count(n*768)+" labels from "+(n===1?"window ":"windows ")+selected.map(x=>x+1).join(", ")+". Keep the same 256 questions in window "+(chosen+1)+". All other query rows stay outside the context.");
}
watch("window",partitions);watch("budget",partitions);partitions();
function curve() {
 const metric=by("task").value, seed=by("seed").value, at=+by("point").value;
 const x=i=>48+54.4*i;
 const values={};
 for(const k of ["fixed","varied"]) {
  const traces=data.history[k];
  values[k]=traces.a.map((r,i)=>seed==="both"?(r[metric]+traces.b[i][metric])/2:traces[seed][i][metric]);
 }
 const all=Object.values(values).flat();
 const lo=Math.floor((Math.min(...all)-.002)*100)/100;
 const hi=Math.ceil((Math.max(...all)+.002)*100)/100;
 const y=v=>9+155*(hi-v)/(hi-lo);
 let svg="<svg viewBox='0 0 624 197' role='img' aria-label='Synthetic skill across the extra 2500 updates. Vertical axis is rescaled for the selected task.'>";
 for(let i=0;i<5;i++){
  const n=lo+(hi-lo)*i/4;
  svg+="<path d='M48 "+y(n)+"H592' fill='none' stroke='var(--line)'/><text x='41' y='"+(y(n)+4)+"' text-anchor='end'>"+fmt(n,3)+"</text>";
 }
 for(let i=0;i<=10;i+=2)svg+="<text x='"+x(i)+"' y='185' text-anchor='middle'>"+count(i*250)+"</text>";
 svg+="<path d='M"+x(at)+" 9V164' stroke='var(--neutral)' stroke-dasharray='3 4'/>";
 for(const k of ["fixed","varied"]){
  const coords=values[k].map((v,i)=>x(i)+","+y(v)).join(" ");
  const col=k==="fixed"?"var(--blue)":"var(--teal)";
  svg+="<polyline points='"+coords+"' fill='none' stroke='"+col+"' stroke-width='2.5' "+(k==="varied"?"stroke-dasharray='7 4'":"")+"/>";
  values[k].forEach((v,i)=>{ svg+="<circle cx='"+x(i)+"' cy='"+y(v)+"' r='"+(i===at?5:3)+"' stroke='"+col+"' stroke-width='2' fill='"+(i===at?col:"var(--paper)")+"'/>"; });
 }
 by("chart").innerHTML=svg+"</svg>";
 put("step",count(at*250));
 put("inspection","Update "+count(at*250)+" · Fixed "+fmt(values.fixed[at])+" · Varied "+fmt(values.varied[at])+
 ". Difference "+change(values.varied[at]-values.fixed[at])+". The vertical scale follows the selected task.");
}
["task","point","seed"].forEach(id=>watch(id,curve));curve();
render("timing",data.times.map(t=>[titles[t.mode]+" / "+t.seed,t.n,fmt(t.staging,1),fmt(t.seconds,1),fmt(t.peak,2)]));
put("timingNote","Sum elapsed time over attempts and take the largest allocated memory peak. Run time includes validation. "+
 (data.incomplete?"Some attempts ended abruptly. These time and memory figures are lower bounds.":"All attempts have recorded timing through a pause or the final measurement.")+
 " These measurements exclude time spent waiting for a worker.");

render("scores",keys.map(k=>[titles[k],...models[k].by_task.map(v=>fmt(v,4)),fmt(models[k].macro,4)]));
const extents=Object.values(comparisons).flatMap(c=>c.interval);
const low=Math.min(0,...extents)-.001,high=Math.max(0,...extents)+.001;
const pos=x=>100*(x-low)/(high-low);
by("effects").innerHTML=Object.entries(names).map(([k,title])=>{
 const row=comparisons[k],left=pos(row.interval[0]),right=pos(row.interval[1]);
 return "<span>"+title+"</span><div class='dumbbell "+(k.startsWith("fixed")?"fixed":"varied")+
  "' style='--zero:"+pos(0)+"%'><i style='left:"+left+"%;width:"+(right-left)+"%'></i><b style='left:"+pos(row.gain)+
  "%'></b></div><div class='num'>"+change(row.gain)+"<br>["+row.interval.map(v=>change(v,4)).join(", ")+"]</div>";
}).join("");
function contrast() {
 const key=by("contrast").value;
 const record=comparisons[key];
 const reasons=[];
 if(record.gain<.005) reasons.push("the mean gain is below 0.005");
 if(Math.min(...record.per_seed)<=0) reasons.push("at least one seed did not improve");
 if(Math.min(...record.task)<-.02) reasons.push("a task lost more than 0.02");
 if(record.interval[0]<=0) reasons.push("the lower endpoint is at or below zero");
 put("guardTitle",names[key]+(record.supported?" passes the rule":" falls short"));
 put("decision","Seed changes are "+change(record.per_seed[0])+" and "+change(record.per_seed[1])+
 ". The smallest task change is "+change(Math.min(...record.task))+" on "+taskNames[record.task.indexOf(Math.min(...record.task))]+
 ". "+(reasons.length?"The comparison falls short because "+reasons.join(" and ")+".":"All four requirements hold."));
}
watch("contrast",contrast);contrast();
function consequences() {
 const n=+by("prevalence").value;
 put("caseCount",n);
 render("minority",keys.map(k=>{
  const q=models[k].quality;
  return [titles[k],pct(q.minority_recall),pct(q.specificity),Math.round(n*q.minority_recall),Math.round((1000-n)*(1-q.specificity))];
 }));
}
watch("prevalence",consequences);consequences();
render("regression",keys.map(k=>[titles[k],pct(models[k].quality.coverage90),fmt(models[k].quality.width90,3)]));
const regression=data.results.regression;
put("tradeoff","Compared with Fixed, Varied narrowed intervals on "+regression.width90_lower+
 " datasets and reduced coverage on "+regression.coverage90_lower+". Under Fixed, "+
 regression.below_nominal_before+" were already below 90% coverage.");
function subset(key) { const g=context[key];return change(g.varied.macro-g.fixed.macro); }
put("subsets","Within the 29 datasets with 3,072 labels, the task-balanced change for Varied versus Fixed is "+subset("long")+
 ". On the 19 smaller contexts it is "+subset("shorter")+". Both seeds improved on "+context.long.wins_both+
 " of the 29 and "+context.shorter.wins_both+" of the 19. Only two long datasets are multiclass. Treat the split as descriptive.");
ladder("limitLadder",[["Start",models.original.macro,"base"],["Temp. 0.9",data.side.temperature,"fixed"],["With answers",data.side.monotone,"varied"],["TabICLv2",models.released.macro,"official"]]);
function calibration(){
 const at=+by("pool").value;
 const choices=[[1,1,2,3],[1,1,0,4],[2/3,2/3,2/3,4]];
 const scores=choices[at],truth=[0,2,0,4];
 const err=scores.map((s,i)=>(s-truth[i])**2);
 render("poolRows",scores.map((s,i)=>[i+1,choices[0][i],truth[i],fmt(s,3),fmt(err[i],3)]));
 put("poolResult","Mean squared error "+fmt(err.reduce((a,b)=>a+b)/4,3)+". "+
 ["The input scores have a tie.","This lower error breaks the ordering. A prediction at score 2 is below the predictions at score 1.","The first three rows now share a value of 2/3. This is the lowest error with ties and order preserved."][at]);
}
watch("pool",calibration);calibration();
const views=["original","ranks","levels","bins"];
render("features",views.map((k,i)=>[["Original","Ranks","Levels","Bins"][i],fmt(data.side[k]),i?change(data.side[k]-data.side.original):"—",data.width[k]]));
function leave(){
 const target=by("which").value;
 render("leave",[...["A","B","C","D"].map(x=>[x,Number(x===target),x===target?"0":"1/3"]),["New query","Hidden","1/4"]]);
}
watch("which",leave);leave();
by("dataset").innerHTML=data.datasets.map((row,i)=>"<option value='"+i+"'>"+(i+1)+" · "+row.task+"</option>").join("");
function work(){
 const r=data.datasets[+by("dataset").value];
 const seed=by("exampleSeed").value;
 const skill=n=>(r.constant-n)/(r.constant+n);
 const start=skill(r["original_"+seed]);
 put("example",count(r.context)+" labeled rows · "+count(r.queries)+" questions · constant loss "+fmt(r.constant,6)+".");
 render("exampleRows",keys.map(k=>{
   const n=r[k==="released"?k:k+"_"+seed],score=skill(n);
   return [titles[k],fmt(n,6),fmt(score),k==="original"?"—":change(score-start)];
 }));
}
watch("dataset",work);watch("exampleSeed",work);work();
})();
