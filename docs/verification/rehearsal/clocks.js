"use strict";
(() => {
  const $ = id => document.getElementById(id);
  const clocks = JSON.parse($("data").textContent).clocks;
  const svg = $("ratePlot");
  const count = v => v.toLocaleString("en-US");
  const pct = v => +(100*v).toFixed(3) + "%";
  const fill = v => v.toExponential(3).replace("e-", "e−");
  const make = (name, attrs, value) => {
    const node = document.createElementNS("http://www.w3.org/2000/svg",name);
    for(const [k,v] of Object.entries(attrs)) node.setAttribute(k,v);
    if(value !== undefined) node.textContent = value;
    svg.append(node);
  };
  function rate(t, peak, warm) {
    if(t <= warm) return peak * t / warm;
    return 1e-7 + (peak - 1e-7) * (1 + Math.cos(Math.PI * (t-warm)/(1-warm))) / 2;
  }
  let closeUp = false;
  function show() {
    const c = clocks[$("rateStage").value][$("rateTask").value];
    const end = closeUp ? 0.05 : 1;
    const t = +$("rateTime").value/1000 * end;
    const a = u => rate(u,c.control_peak,c.warmup);
    const b = u => rate(u,c.reference_peak,0.01);
    const W = Math.max(206, Math.round(svg.getBoundingClientRect().width) || 550);
    const H = W < 440 ? 180 : 208;
    const x = u => 60 + u/end * (W-84);
    const ymax = Math.max(c.reference_peak,c.control_peak);
    const y = r => H - 26 - (H-44) * r / ymax;
    svg.setAttribute("viewBox","0 0 "+W+" "+H);
    svg.replaceChildren();
    for(const h of [0,0.5,1]) {
      make("line",{x1:x(0),x2:x(end),y1:y(ymax*h),y2:y(ymax*h),stroke:"#c2d7cd"});
    }
    for(const level of [0,0.5,1]){
      const label = level === 0 ? "0" : (level*ymax).toExponential(2).replace("e-","e−");
      make("text",{x:54,y:y(ymax*level)+4,"text-anchor":"end",style:"font-size:10px"},label);
    }
    for(const v of [0,end/2,end]) {
      make("text",{x:x(v),y:H-6,"text-anchor":v===0?"start":v===end?"end":"middle"},pct(v));
    }
    for(const [fn,color,dash] of [[a,"#00695e","none"],[b,"#ab4a1f","6 5"]]) {
      const points = [0,c.warmup,0.01,...Array.from({length:300},(_,i)=>(i+1)*end/300)];
      const line = points.filter(v=>v<=end).sort((v,w)=>v-w).map(u=>x(u)+","+y(fn(u))).join(" ");
      make("polyline",{points:line,stroke:color,fill:"none","stroke-width":2.5,"stroke-dasharray":dash});
    }
    for(const [pos,value] of c.points) if(pos<=end) {
      make("circle",{cx:x(pos),cy:y(value),r:3.3,fill:"#00695e",stroke:"#fffefa","stroke-width":0.8});
    }
    make("line",{x1:x(t),x2:x(t),y1:9,y2:H-26,stroke:"#172c33","stroke-width":1.5});
    for(const [fn,color] of [[a,"#00695e"],[b,"#ab4a1f"]]) {
      make("circle",{cx:x(t),cy:y(fn(t)),r:4.2,fill:"#fffefa",stroke:color,"stroke-width":2.3});
    }
    $("ratePosition").textContent = pct(t);
    $("rateOld").textContent = t ? fill(a(t)) : "—";
    $("rateReference").textContent = t ? fill(b(t)) : "—";
    $("rateFacts").textContent = "The r0 warmup spans about " + pct(c.warmup) +
      " of " + count(c.goal) + " tables. The released model warms up for " +
      count(c.reference_updates/100) + " of " + count(c.reference_updates) + " updates.";
    $("rateCounts").textContent = c.actual_updates ?
      "The rehearsal recorded " + count(c.actual_updates) + " optimizer updates for " +
      count(c.applied) + " applied tables in this specialist and stage. That averages " +
      (c.applied/c.actual_updates).toFixed(1) + " tables per update. The released recipe uses 64." :
      "This stage has no saved training measurements in this report.";
  }
  $("rateZoom").onclick = () => {
    closeUp = !closeUp;
    $("rateZoom").setAttribute("aria-pressed",String(closeUp));
    $("rateZoom").textContent = closeUp ? "View full stage" : "Inspect first 5%";
    $("rateTime").value = closeUp ? 200 : 505;
    show();
  };
  for(const name of ["rateStage","rateTask","rateTime"]) $(name).addEventListener("input",show);
  $("rateLesson").addEventListener("toggle",show);
  window.addEventListener("resize",show);
  show();
})();
