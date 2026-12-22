"use strict";
(() => {
const $=id=>document.getElementById(id);
const data=JSON.parse($("data").textContent);
const nf=(x,k=0)=>x==null?"—":x.toLocaleString("en-US",{minimumFractionDigits:k,maximumFractionDigits:k});
const money=x=>"$"+nf(x,2);
const add=(el,tag,text)=>{
 const child=document.createElement(tag);
 if (text!=null)child.textContent=text;
 el.appendChild(child);
 return child;
};
const facts=(id,fields)=>{
 const dl=$(id);
 dl.replaceChildren();
 for(const [k,v] of fields){
  const cell=add(dl,"div");
  add(cell,"dt",k);
  const x=add(cell,"dd",v);
  if(String(v).length>8)x.className="small";
 }
};
const plot=$("plot"), point=$("point");
let which=2,xStep,x0;
function draw(){
 const attempt=data[which],rows=attempt.rows, key=$("measure").value;
 const limit=key+"_limit";
 const label=key==="norm"?"Gradient norm":"Pinball loss";
 const step=Number(point.value),row=rows[step-1],blocked=step===rows.length;
 const W=Math.max(210,plot.clientWidth),H=270,top=17,bottom=H-35;
 x0=41;
 xStep=(W-x0-14)/(rows.length-1);
 const max=Math.max(...rows.map(q=>Math.max(q[key]||0,q[limit]||0)));
 const high=Math.ceil(max*2)/2;
 const x=i=>x0+(i-1)*xStep,y=v=>bottom-v*(bottom-top)/high;
 plot.replaceChildren();
 plot.setAttribute("viewBox",[0,0,W,H].join(" "));
 plot.setAttribute("aria-label",label+" over "+rows.length+" attempted steps, including the last blocked step");
 function svg(tag,attrs,text){
   const el=document.createElementNS("http://www.w3.org/2000/svg",tag);
   for(const [k,v] of Object.entries(attrs))el.setAttribute(k,String(v));
   if(text!=null)el.textContent=text;
   plot.appendChild(el);
   return el;
 }
 for(let i=0;i<=4;i++){
   const tick=high*i/4;
   svg("line",{x1:x0,x2:x(rows.length),y1:y(tick),y2:y(tick),stroke:"#d1dad5"});
   svg("text",{x:x0-6,y:y(tick)+4,"text-anchor":"end"},nf(tick,2));
 }
 for(const i of [1,Math.round(rows.length/3),Math.round(2*rows.length/3),rows.length])
   svg("text",{x:x(i),y:bottom+21,"text-anchor":"middle"},String(i));
 const path=(k,color,dash)=>{
   const pts=rows.filter(q=>q[k]!=null).map(q=>x(q.step)+","+y(q[k])).join(" ");
   svg("polyline",{points:pts,stroke:color,fill:"none","stroke-width":1.9,"stroke-dasharray":dash});
 };
 path(key,"#00695e","none"); path(limit,"#ab4a1f","6 5");
 svg("line",{x1:x(step),x2:x(step),y1:top,y2:bottom,stroke:"#172c33","stroke-dasharray":"2 3"});
 for(const p of rows){
   if(p[key]===null)continue;
   if(p.alert||p.step===step)
     svg("circle",{cx:x(p.step),cy:y(p[key]),r:p.step===step?5:3.5,stroke:p.step===step?"#172c33":"#fff",fill:p.alert?"#d55e00":"#00695e"});
 }
 const window=rows.slice(Math.max(0,step-5),step),count=window.filter(r=>r.alert).length;
 $("step").textContent=nf(step)+" of "+nf(rows.length);
 facts("headline",[["Applied tables",nf(attempt.applied)],["Saved tables",nf(attempt.saved)],["Applied updates",nf(attempt.steps)],["Blocked batch",nf(rows.at(-1).batch)]]);
 $("window").replaceChildren();
 for(const q of window){
   const status=q.alert?"alarm":q.step<=20?"initial":"OK";
   add($("window"),"span",q.step+" · "+status).className=q.alert?"alarm":"";
 }
 const reason=row.norm===null?"The final reading was missing.":row.norm>row.norm_limit&&row.norm_limit!==null?"The norm crossed its threshold.":row.loss>row.loss_limit&&row.loss_limit!==null?"The loss crossed its threshold.":"";
 $("flag").textContent=step<=20?"Calibrating the running averages.":nf(count)+" of the last "+nf(window.length)+" flagged. "+reason;
 facts("values",[[label,nf(row[key],4)],["Threshold",nf(row[limit],4)],["Microbatches combined",nf(row.batch)+" tables"],["Applied rate",nf(row.lr,7)]]);
 $("ending").textContent=(blocked?"Stopped before update. ":"Applied. ")+nf(row.tables)+" regression tables have contributed to the model.";
}
function choose(n){
 which=n;
 for(const btn of $("attempt").querySelectorAll("button"))btn.setAttribute("aria-pressed",String(Number(btn.value)===n));
 point.max=data[n].rows.length;
 point.value=point.max;
 draw();
}
for(const btn of $("attempt").querySelectorAll("button"))btn.addEventListener("click",()=>choose(Number(btn.value)));
$("measure").addEventListener("change",draw);
point.addEventListener("input",draw);
plot.addEventListener("click",e=>{
 point.value=Math.round((e.clientX-plot.getBoundingClientRect().left-x0)/xStep)+1;
 draw();
});
window.addEventListener("resize",draw);
let posted=0,staging=0,reserved=0;
for(const [i,d] of data.entries()){
 const row=add($("charges"),"tr");
 add(row,"th",["First","Second","Third"][i]);
 for(const v of [nf(d.saved),nf(d.applied),nf(d.rows.at(-1).batch),nf(d.steps),money(d.reserved),money(d.modeled),money(d.charges.posted)])add(row,"td",v);
 posted+=d.charges.posted;staging+=d.charges.staging;reserved+=d.reserved;
}
$("billing").textContent=money(posted+staging)+" posted including storage. The full "+money(reserved)+" stays reserved against the $150 allowance, leaving "+money(150-reserved)+" for the fresh run.";
$("cutoff").textContent="The provider may revise these charges. Posted hours covered "+data.reduce((s,d)=>s+d.charges.covered,0)+" of 6 jobs through the respective UTC cutoffs of "+data.map(d=>d.charges.through.slice(0,16).replace("T"," ")).join(", ")+".";
choose(2);
})();
