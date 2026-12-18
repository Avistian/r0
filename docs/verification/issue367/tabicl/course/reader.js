"use strict";
const byId=id=>document.getElementById(id);
const evidence=JSON.parse(byId("evidence").textContent);
const names={"10000":"Four equal shares",native45:"45% Native","history-nine":"History + Nine",
             typed:"All new graphs",blend:"Matched equal",more:"Matched Native",
             pair:"Matched History + Nine",search:"Search challenger"};
const tasks={macro:"Task mean",binary:"Binary",multiclass:"Multiclass",regression:"Regression"};
const fixed=(n,places=3)=>Number(n).toFixed(places).replace("-","−");
const signed=(n,places=3)=>(n>0?"+":"")+fixed(n,places);
const mean=values=>values.reduce((sum,v)=>sum+v,0)/values.length;
const num=value=>value.toLocaleString("en-US");
const minus=n=>fixed(n).replace(/^0\./,".").replace(/^−0\./,"−.");
const five=n=>fixed(n,5).replace(/^0\./,".").replace(/^−0\./,"−.");
const clean=n=>Number.isInteger(n)?String(n).replace("-","−"):fixed(n);
const colors=["var(--teal)","var(--blue)","var(--orange)","var(--purple)","var(--ochre)"];
const firstRows=["10000","native45","history-nine"];
const scaleMax=.45;
function ladder(){
  const score=evidence.controls;
  const control=mean(evidence.screen.real["10000"].map(r=>r.macro));
  const rows=[["Released TabICLv2",score.released.macro,"reference"],
    ["Boosted tree",score.tree.macro,""],["Four equal shares",control,"featured"],
    ["Linear",score.linear.macro,""],["Five neighbors",score.knn.macro,""]];
  byId("ladder").innerHTML=rows.map(([label,value,cls])=>
    `<div class="ladder-row ${cls}"><span>${label}</span>
    <div class="lane" aria-hidden="true"><div style="width:${value*100/scaleMax}%"></div></div>
    <b>${fixed(value,5)}</b></div>`).join("");
}
function runLesson(){
  const lesson=evidence.lesson, kind=byId("kind").value, count=Number(byId("size").value);
  const alt=byId("alternate").checked, lab=lesson.results[kind];
  const selected=lab.observations.find(r=>r.size===count && r.alternate===alt);
  const rules={
    binary:["Positive values map to right. All other values map to left.","Positive values map to left. All other values map to right."],
    multiclass:["Oak maps to south, elm to east and pine to west.","Oak maps to east, elm to west and pine to south."],
    regression:["The target is 1 + 2 × value.","The target is −1 − 2 × value."]};
  byId("rule").textContent=count+" labeled rows. "+rules[kind][Number(alt)];
  byId("given").textContent=count===6?"All six labeled rows":"First six labeled rows";
  byId("context").innerHTML=lesson.context.map((r,i)=>{
    const y=selected.labels[i];
    return `<tr><td>${clean(r.values[0])}</td><td>${r.values[1]}</td><td>${typeof y==="string"?y:clean(y)}</td></tr>`;
  }).join("");
  byId("answers").innerHTML=lesson.queries.map((r,i)=>{
    const v=selected.predictions[i], target=selected.actual[i], classification=lab.classes.length>0;
    const value=classification?lab.classes[v.indexOf(Math.max(...v))]:fixed(v);
    const correct=classification?target:clean(target);
    const detail=classification?`${fixed(Math.max(...v)*100,2)}% confidence`:`absolute error ${fixed(Math.abs(v-target))}`;
    return `<div class="prediction"><span>${clean(r.values[0])} · ${r.values[1]}</span><b>${value}</b>
      <small>Answer ${correct} · ${detail}</small></div>`;
  }).join("");
}
function metric(){
  const p=byId("prob").valueAsNumber,c=.5,m=2*(1-p)**2;
  byId("probability").textContent=fixed(p,2);
  byId("brier").textContent=fixed(m);
  byId("skill").textContent=signed((c-m)/(c+m));
  byId("relative").textContent=signed(100*(m/c-1),1)+"%";
}
function requests(){
  byId("block").innerHTML=[8,16,32,64].map(width=>`<tr><th>${width}</th>`+Array.from({length:4},()=>
    '<td aria-label="One of each task"><span class="teal"></span><span class="orange"></span><span class="blue"></span></td>'
  ).join("")+"</tr>").join("");
}
function seriesData(key){
  const long=evidence.long;
  return Object.entries(long.evaluations).map(([step,rows])=>({
    step:Number(step),a:rows[0][key],b:rows[1][key],
    monitor:mean(long.curves.map(items=>items.find(x=>x.step===Number(step))[key]))
  }));
}
function trajectory(){
  const chart=byId("trajectory"),key=byId("curveTask").value;
  const rows=seriesData(key), w=Math.floor(chart.getBoundingClientRect().width);
  if(w<160)return;
  const h=w<420?216:226, x=n=>46+(w-68)*n/10000, y=v=>14+(h-48)*(.65-v)/1.05;
  const parts=[`<svg role="img" width="${w}" height="${h}" aria-label="${tasks[key]} skill from initialization to 10,000 updates. Exact values follow.">`];
  for(const value of [-.4,-.2,0,.2,.4,.6]){
    parts.push(`<line x1="46" y1="${y(value)}" x2="${w-18}" y2="${y(value)}" stroke="${value===0?"var(--edge)":"var(--mesh)"}"/>
    <text x="38" y="${y(value)+4}" text-anchor="end">${fixed(value,1)}</text>`);
  }
  rows.forEach(r=>{
    parts.push(`<text x="${x(r.step)}" y="${h-10}" text-anchor="middle">${r.step===0?"0":r.step/1000+"k"}</text>`);
  });
  for(const [field,color] of [["monitor",colors[2]],["b",colors[1]],["a",colors[0]]]){
    const points=rows.map(r=>x(r.step)+","+y(r[field])).join(" ");
    const dash=field==="monitor"?'stroke-dasharray="6 4"':"";
    parts.push(`<polyline fill="none" stroke="${color}" ${dash} stroke-width="2.1" points="${points}"/>`);
    for(const r of rows){
      const label=`${num(r.step)} updates, ${field==="monitor"?"synthetic mean":"seed "+field.toUpperCase()}, skill ${fixed(r[field],5)}`;
      const shape=field==="b"?`rect x="${x(r.step)-4.5}" y="${y(r[field])-4.5}" width="9" height="9"`:
        `circle cx="${x(r.step)}" cy="${y(r[field])}" r="${field==="a"?3.15:2.4}"`;
      parts.push(`<${shape} fill="${color}" stroke="var(--paper)" stroke-width="1"><title>${label}</title></${field==="b"?"rect":"circle"}>`);
    }
  }
  chart.innerHTML=parts.join("")+"</svg>";
  byId("curveTable").innerHTML=rows.map(r=>`<tr><th>${num(r.step)}</th><td>${minus(r.a)}</td>
    <td>${minus(r.b)}</td><td>${minus(r.monitor)}</td></tr>`).join("");
  const endpoint=rows.at(-1),start=rows[0];
  const gain=(endpoint.a+endpoint.b-start.a-start.b)/2;
  byId("curveNote").textContent=`${tasks[key]} on real development data gained ${fixed(gain,4)} from initialization, averaged over both seeds. The synthetic measure uses the 96-table monitor.`;
}
function intervals(host,items,places=5,measure="skill"){
  const w=Math.floor(host.getBoundingClientRect().width);
  if(w<160)return;
  const bound=Math.max(...items.flatMap(item=>item.interval).map(Math.abs),.0001)*1.12;
  const x=v=>w/2+v*(w/2-12)/bound;
  host.innerHTML=items.map(({label,gain,interval})=>{
    const [lo,hi]=interval,color=lo>0?colors[0]:hi<0?colors[2]:"var(--ink)";
    return `<div class="whiskers"><div class="interval-heading"><b>${label}</b>
    <span>${signed(gain,places)} [${signed(lo,places)}, ${signed(hi,places)}]</span></div>
    <svg aria-hidden="true" width="${w}" height="36">
    <line x1="0" x2="${w}" y1="18" y2="18" stroke="var(--mesh)"/>
    <line x1="${x(0)}" x2="${x(0)}" y1="2" y2="34" stroke="var(--edge)" stroke-dasharray="3 2"/>
    <path d="M${x(lo)} 12v12 M${x(lo)} 18H${x(hi)} M${x(hi)} 12v12" fill="none" stroke="${color}" stroke-width="2"/>
    <circle cx="${x(gain)}" cy="18" r="4.6" fill="${color}"/>
    </svg></div>`;
  }).join("")+`<div class="three"><span>Lower ${measure} ←</span><span>Zero</span><span>→ Higher ${measure}</span></div>`;
}
function compareRecall(){
  const {report,contrasts}=evidence.behavior;
  const control=report["10000"].imbalanced, official=report.released.imbalanced;
  const names={accuracy:"Accuracy",rare_recall:"Minority recall",other_recall:"Majority recall",balanced_accuracy:"Balanced accuracy"};
  byId("recallScores").innerHTML=Object.entries(names).map(([k,label])=>
    `<tr${k==="rare_recall"?" data-accent":""}><th>${label}</th><td>${fixed(control[k]*100,2)}%</td>`+
    `<td>${fixed(official[k]*100,2)}%</td><td>${signed((control[k]-official[k])*100,2)}</td></tr>`).join("");
  const change=contrasts["10000"].released.imbalanced;
  intervals(byId("recallIntervals"),["rare_recall","other_recall"].map(k=>({
    label:names[k],gain:100*change[k].delta,interval:change[k].interval.map(n=>100*n)
  })),2,"recall");
  byId("aucControl").textContent=fixed(control.auc,4);
  byId("aucOfficial").textContent=fixed(official.auc,4);
}
function compareFirst(){
  const rows=firstRows.map((key,i)=>[key,[2500,5000,7500,10000].map(step=>{
    const values=i===0?evidence.long.evaluations[step]:evidence.early[key][step];
    return mean(values.map(r=>r.macro))
  })]);
  byId("firstScores").innerHTML=rows.map(([key,values])=>`<tr><th>${names[key]}</th>`+values.map((v,j)=>
    `<td class="${v===Math.max(...rows.map(x=>x[1][j]))?"hot":""}">${five(v)}</td>`).join("")+"</tr>").join("");
  intervals(byId("firstIntervals"),firstRows.slice(1).map(k=>({label:names[k],...evidence.screen.effects[k].macro})));
}
function shares(){
  const sources=["Common graphs","Native","History","Nine-wide","Equal-weight"];
  const mixtures=[["Matched equal",[5000,1250,1250,1250,1250]],["Native-heavy",[5000,2250,1250,1250,250]],["History + Nine",[5000,0,2500,2500,0]]];
  byId("allocations").innerHTML=mixtures.map(([label,counts])=>
    `<div class="alloc-row" aria-hidden="true"><b>${label}</b><div>`+counts.map((v,i)=>
      v?`<span style="flex:${v};background:${colors[i]}"></span>`:"").join("")+"</div></div>").join("");
  byId("sourcesTable").innerHTML=sources.map((name,i)=>
    `<tr><th><span class="swatch" style="background:${colors[i]}"></span>${name}</th>`+
    mixtures.map(m=>`<td>${num(m[1][i])}</td>`).join("")+"</tr>").join("");
}
function citations(){
  for(const [path,digest] of Object.entries(evidence.files)){
    const row=document.createElement("p"),label=document.createElement("b");
    label.textContent=path;
    row.append(label,document.createElement("br"),digest);
    byId("files").appendChild(row);
  }
}
function redraw(){
  trajectory();compareFirst();compareRecall();
}
for(const id of ["kind","size","alternate"])byId(id).addEventListener("change",runLesson);
byId("prob").addEventListener("input",metric);
byId("curveTask").addEventListener("change",trajectory);
ladder();requests();shares();runLesson();metric();citations();redraw();
let previousWidth=0;
new ResizeObserver(entries=>{
  const width=entries[0].contentRect.width;
  if(width!==previousWidth){previousWidth=width;redraw()}
}).observe(byId("trajectory"));
window.addEventListener("beforeprint",redraw);
window.addEventListener("afterprint",redraw);
