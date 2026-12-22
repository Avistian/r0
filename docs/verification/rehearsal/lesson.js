"use strict";
(() => {
  const $ = id => document.getElementById(id);
  const el = (tag, text, cls) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (cls) node.className = cls;
    return node;
  };
  const decimal = (n, digits = 3) => (n === "" || n == null) ? "—" : (+n).toFixed(digits);
  const count = n => Number(n).toLocaleString("en-US");
  const pct = n => decimal(n * 100, 2) + "%";
  const sum = (rows, key) => rows.reduce((v,r) => v + Number(r[key]), 0);
  const money = n => "$" + decimal(n, 2);
  const d = JSON.parse($("data").textContent);
  const s = d.summary, points = d.curve;
  const full = s.curve === "COMPLETE";
  const stages = d.inventory.map(r => r.stage);
  const metrics = $("measure");
  const slide = $("moment");
  if (d.ranking.length===points.length) {
    metrics.add(new Option("Binary ROC AUC","binary_auc"));
    metrics.add(new Option("Multiclass ROC AUC","multiclass_auc"));
  }
  const caps = {A:"4,096", B:"25,000", C:"60,000"};
  const defs = (node, values) => {
    node.replaceChildren();
    for (const [label, value] of values) {
      const row = el("div");
      row.append(el("dt", label), el("dd", value));
      node.append(row);
    }
  };
  function table(id, title, labels, values) {
    const wrapper = el("div", undefined, "scroller");
    wrapper.setAttribute("role","region");
    wrapper.setAttribute("aria-label", title);
    wrapper.tabIndex = 0;
    const t = el("table");
    t.setAttribute("aria-label", title);
    const head = t.createTHead().insertRow();
    for (const label of labels) {
      const th = el("th", label);
      th.scope = "col";
      head.append(th);
    }
    const body = t.createTBody();
    for (const valuesRow of values) {
      const tr = body.insertRow();
      for (const value of valuesRow) tr.append(el("td", value));
    }
    wrapper.append(t);
    $(id).replaceChildren(wrapper);
    return t;
  }
  function options(id, choices, change, value) {
    const group = $(id);
    const select = code => {
      for (const b of group.children) b.setAttribute("aria-pressed", String(b.dataset.code === code));
      change(code);
    };
    for (const code of choices) {
      const b = el("button", code === "*" ? "All stages" : "Stage " + code);
      b.dataset.code = code;
      b.onclick = () => select(code);
      group.append(b);
    }
    select(value);
  }
  $("status").textContent = (full ? "All stages" : "Partial run") + "  /  50M " +
    (s.production === "HOLD" ? "on hold" : "unqualified");
  const last = points.at(-1);
  $("intro").textContent = "Two specialists, one live input stream. Across " +
    count(s.steps) + " optimizer updates, development loss relative to a constant predictor moved from " +
    decimal(points[0].relative_loss) + " to " + decimal(last.relative_loss) +
    ". The hardware measurements show whether scaling is practical.";
  defs($("facts"), [
    ["Verified tables", count(s.tables)], ["Graph fits", count(s.fits)],
    ["Additional draws", count(s.additional)], ["Equal-weight tables", count(s.equal)]
  ]);

  let view, windowCode, scale;
  function paint() {
    const w = Math.max(256, Math.floor($("plot").parentNode.clientWidth));
    const h = w < 480 ? 246 : 290, left = 51, right = w - 14, top = 14, bottom = h - 36;
    const key = metrics.value;
    const error = key.includes("loss");
    $("axis").textContent = metrics.selectedOptions[0].textContent + " · " +
      (error ? "lower is better" : "higher is better");
    const x0 = +view[0].tables, x1 = +view.at(-1).tables;
    const xs = v => left + (v - x0) * (right - left) / (x1 - x0);
    const values = view.map(p => +p[key]);
    const padding = Math.max(0.00005, (Math.max(...values) - Math.min(...values)) * 0.1);
    const lo = Math.min(...values) - padding, hi = Math.max(...values) + padding;
    const ys = v => bottom - (v - lo) * (bottom - top) / (hi - lo);
    const n = Math.min(+slide.value, view.length - 1);
    const current = view[n];
    const svg = $("plot");
    svg.setAttribute("viewBox", [0,0,w,h].join(" "));
    svg.setAttribute("aria-label", metrics.selectedOptions[0].textContent + " from " +
      decimal(values[0],5) + " to " + decimal(values.at(-1),5) + " at " + view.length + " measured checkpoints");
    svg.replaceChildren();
    function draw(tag, attrs, text) {
      const p = document.createElementNS(svg.namespaceURI, tag);
      for (const [k,v] of Object.entries(attrs)) p.setAttribute(k, v);
      if (text !== undefined) p.textContent = text;
      svg.append(p);
    }
    const precision = hi-lo < 0.004 ? 5 : hi-lo < 0.08 ? 4 : 2;
    for (let i=0;i<=4;i++) {
      const v = lo + (hi-lo)*i/4, y = ys(v);
      draw("line",{x1:left,y1:y,x2:right,y2:y,stroke:"#dce4df"});
      draw("text",{x:left-6,y:y+4,"text-anchor":"end","textLength":precision === 5?44:38,
        "lengthAdjust":"spacingAndGlyphs"}, decimal(v,precision));
    }
    if (key.endsWith("relative_loss") && lo<1 && hi>1) {
      draw("line",{x1:left,y1:ys(1),x2:right,y2:ys(1),stroke:"#ba6336","stroke-dasharray":"5,4"});
    }
    const nx = w<540 ? 2 : 4;
    for (let i=0;i<=nx;i++) {
      const v=x0+(x1-x0)*i/nx;
      draw("text", {x:xs(v),y:bottom+23,"text-anchor":i===0?"start":i===nx?"end":"middle"},
        count(Math.round(v)));
    }
    draw("line",{x1:xs(+current.tables),y1:top,x2:xs(+current.tables),y2:bottom,
      stroke:"#84aca5","stroke-dasharray":"4,3"});
    draw("polyline",{points:view.map(p=>[xs(+p.tables),ys(+p[key])].join(",")).join(" "),
      fill:"none",stroke:"#00695e","stroke-width":2.5,"stroke-linejoin":"round"});
    view.forEach((p,i) => {
      if (n!==i) draw("circle",{cx:xs(+p.tables),cy:ys(+p[key]),r:3.3,fill:"#00695e",
        stroke:"#fffefa","stroke-width":1.1,class:"point"});
    });
    draw("circle",{cx:xs(+current.tables),cy:ys(+current[key]),r:6.2,fill:"#c45b22",stroke:"#fffefa","stroke-width":2});
    const card = $("readout");
    const digits = Math.max(4,precision);
    const dl=el("dl");
    const entry = n===0 && windowCode!=="*" && +current.tables>0;
    card.replaceChildren(el("span",windowCode!=="*"? "Stage "+windowCode+(entry?" · Entry":""):
      (+current.tables===0?"Initialization":"Stage "+current.stage),"eyebrow"),
      el("span",decimal(current[key],digits),"big"),el("strong",count(current.tables)+" tables"),
      el("p",count(current.updates)+" optimizer updates","caption"),dl);
    defs(dl,[["Binary log loss",decimal(current.binary_log_loss)],
      ["Multiclass log loss",decimal(current.multiclass_log_loss)],
      ["Regression R²",decimal(current.regression_r2)],["Relative loss",decimal(current.relative_loss)]]);
    scale = {xs,viewBox:w};
    slide.setAttribute("aria-valuetext", count(current.tables) + " tables, " + decimal(current[key],digits));
    $("xnote").textContent = "Horizontal axis · Total training tables. " +
      (windowCode==="*" ? (stages.length>1?"Each dot marks a saved checkpoint. Zoom into a later stage to separate the final points.":"Each dot marks a saved checkpoint.") :
       "The first point is the stage entry. The vertical scale adjusts to this selection.");
  }
  function showStage(code) {
    windowCode=code;
    view=points;
    if (code!=="*") {
      const start=points.findIndex(p=>p.stage===code);
      view=points.slice(Math.max(start-1,0)).filter((p,i)=>!i||p.stage===code);
    }
    slide.max=view.length-1;
    slide.value=slide.max;
    paint();
  }
  $("plot").onclick=e=>{
    const rect=$("plot").getBoundingClientRect();
    const x=(e.clientX-rect.left)*scale.viewBox/rect.width;
    const dist=view.map(p=>Math.abs(scale.xs(+p.tables)-x));
    slide.value=dist.indexOf(Math.min(...dist));
    paint();
  };
  slide.oninput=paint;
  metrics.onchange=paint;
  options("tabs",["*",...stages],showStage,"*");
  window.addEventListener("resize",paint);
  table("allpoints","All matched checkpoints",["Stage","Tables","Updates","Relative loss","Binary loss","Multiclass loss","R²"],
    points.map(p=>[p.stage,count(p.tables),count(p.updates),decimal(p.relative_loss,5),decimal(p.binary_log_loss,4),
      decimal(p.multiclass_log_loss,4),decimal(p.regression_r2,4)]));
  if (d.ranking.length) {
    const coverage = (r,k) => r[k+"_splits"]+" / "+(+r[k+"_splits"] + +r[k+"_undefined_splits"]);
    table("rankings","Measured ROC AUC",["Stage","Tables","Binary AUC","Splits","Multiclass AUC","Splits","Undefined class contrasts"],
      d.ranking.map(r=>[r.stage,count(r.tables),decimal(r.binary_auc,5),coverage(r,"binary"),
        decimal(r.multiclass_auc,5),coverage(r,"multiclass"),+r.multiclass_undefined_classes + +r.binary_undefined_classes]));
  } else $("rankings").textContent="The local scoring pass is pending.";
  table("boundary","Paired stage evaluations",["Stage","Training cap","Review cap","Entry loss","Exit loss","Change"],
    stages.map(code=>{
      const [a,b]=d.reviews.filter(r=>r.scope===code);
      return [code,caps[code],count(a.context_cap),decimal(a.loss,5),b?decimal(b.loss,5):"Pending",
        b?decimal(b.loss-a.loss,5):"—"];
    }));
  table("fast","Nine-dataset reviews",["Stage","Stage updates","Tables","Relative loss"],
    d.reviews.filter(r=>r.scope==="fast").map(r=>[r.stage,count(r.stage_updates),count(r.tables),decimal(r.loss,5)]));
  table("probes","Synthetic skill",["Stage","Stage updates","Tables","Binary","Multiclass","Regression"],
    d.synthetic.map(r=>[r.stage,count(r.stage_updates),count(r.tables),decimal(r.binary),decimal(r.multiclass),decimal(r.regression)]));
  function training() {
    const rows = d.training.filter(r=>r.task===$("specialist").value);
    const loss = x => +x>10000 ? Number(x).toExponential(3) : decimal(x,5);
    table("dynamics","Training loss by specialist and interval",["Stage","Through","Task tables","Rate","Median loss","Peak loss","Peak grad norm","Loss spikes"],
      rows.map(r=>[r.stage,count(r.through),count(r.tables),decimal(r.end_lr,8),loss(r.median_loss),
        loss(r.max_loss),decimal(r.max_norm,3),r.loss_spikes]));
  }
  $("specialist").onchange=training;
  training();
  function probeHeight() {
    const rows = d.synthetic_sizes.filter(r=>r.rows===$("probeHeight").value);
    const values=d.synthetic.map(record=>{
      const group=rows.filter(r=>r.stage===record.stage&&r.tables===record.tables);
      const value=task=>{
        const m=group.find(r=>r.task===task);
        return decimal(m.skill,4)+" ("+m.count+")";
      };
      return [record.stage,count(record.tables),value("binary"),value("multiclass"),value("regression")];
    });
    table("probeDetail","Synthetic skill with task counts",["Stage","Tables","Binary (n)","Multiclass (n)","Regression (n)"],values);
  }
  $("probeHeight").onchange=probeHeight;
  probeHeight();
  function timing(stage) {
    const t=d.timings.find(row=>row.stage===stage);
    const band=el("div",undefined,"band"), legend=el("div",undefined,"legend");
    for (const [label,cls,seconds] of [["Model","model",t.model_s],["Queue","queue",t.queue_s],
      ["Transfer","copy",t.transfer_s]]) {
      const frac=+seconds/+t.active_s;
      const b=el("div",undefined,cls);
      b.style.width=(100*frac)+"%";
      band.append(b);
      const item=el("span");
      item.append(el("i",undefined,cls),label+" "+pct(frac));
      legend.append(item);
    }
    $("bar").replaceChildren(band,legend);
    const dl=el("dl",undefined,"values");
    $("times").replaceChildren(dl);
    defs(dl,[["Active MFU",pct(t.active_mfu)],["Exposed input wait",pct(t.wait_fraction)],
      ["Peak GPU allocation",decimal(t.max_allocated_gib,1)+" GiB"],["Longest queue wait",decimal(t.input_p100_s,2)+" s"]]);
    $("explain").textContent="Across "+count(t.microbatches)+" microbatches of "+t.min_batch+" to "+count(t.max_batch)+
      " tables, "+count(t.input_over_100ms)+" queue waits lasted at least 100 ms. The throughput targets are less than 5% exposed input wait and at least 30% active MFU.";
    const workers=$("workers");
    workers.max=t.workers;
    workers.value=t.workers;
    function update() {
      const ideal=+t.capacity_tps*workers.value/t.workers;
      $("capacity").textContent=workers.value+" / "+t.workers+" workers";
      $("estimate").textContent="The observed learner demanded "+decimal(t.learner_tps,1)+
        " tables/s. These producers could supply at most "+decimal(ideal,1)+
        " tables/s at the same CPU cost, implying a sustained wait of at least "+
        pct(Math.max(0,1-ideal/t.learner_tps))+".";
    }
    workers.oninput=update;
    update();
  }
  options("timingTabs",stages,timing,"A");
  table("throughput","Time denominators and training memory",["Stage","Compute MFU","Active MFU","Worker MFU","Wait","Median GiB","Peak GiB","Reserved GiB"],
    d.timings.map(t=>[t.stage,pct(t.compute_mfu),pct(t.active_mfu),pct(t.worker_mfu),pct(t.wait_fraction),
      decimal(t.median_allocated_gib,1),decimal(t.max_allocated_gib,1),decimal(t.max_reserved_gib,1)]));
  table("qual","Maximum-shape qualifications",["Stage","Head","Rows","Features","Batch","Peak GiB","Seconds"],
    d.qualification.map(q=>[q.stage,q.classification==="True"?"Classification":"Regression",count(q.rows),
      q.width,q.batch,decimal(q.peak_gib,2),decimal(q.seconds,2)]));
  table("inventory","Accepted training tables",["Stage","Binary","Multiclass","Regression","Categorical input","Table total"],
    d.inventory.map(r=>[r.stage,...["binary","multiclass","regression","categorical","tables"].map(k=>count(r[k]))]));
  $("reconcile").textContent=count(s.fits)+" graph fits + "+count(s.additional)+" additional draws + "+
    count(s.equal)+" Equal-weight tables = "+count(s.tables)+" distinct inputs. The learner excluded "+
    count(s.refusals)+" refused candidates.";
  table("draws","Distribution of accepted draws per fit",["Stage","1 draw","2 draws","3 draws","4 draws","Total fits"],
    d.inventory.map(r=>[r.stage,...[1,2,3,4].map(i=>count(r["draws_"+i])),count(r.fits)]));
  function sizeCard(code) {
    const stats=d.dimensions.find(r=>r.stage===code), bins=d.shapes.filter(r=>r.stage===code);
    const measure=$("volume").value;
    defs($("sizeStats"),[["Median rows",count(stats.median_rows)],["Mean rows",decimal(stats.mean_rows,1)],
      ["Median features",count(stats.median_width)],["Mean feature cells",count(Math.round(stats.mean_cells))]]);
    const label=(lo,hi)=>count(lo)+"–"+count(hi);
    const keys = new Map(), widths = new Map();
    for(const r of bins){
      const key=label(r.row_low,r.row_high);
      if(!keys.has(key))keys.set(key,[]);
      keys.get(key).push(+r[measure]);
      widths.set(r.width_high,label(r.width_low,r.width_high));
    }
    const display = value=>measure==="model_s" ? decimal(value,2) : count(value);
    const t=table("matrix","Training table coverage",["Rows",...widths.values(),"Total"],
      Array.from(keys,([label,row])=>[label,...row.map(display),display(row.reduce((x,y)=>x+y,0))]));
    const max=Math.log1p(Math.max(...bins.map(r=>+r[measure])));
    let index=0;
    for(const tr of t.tBodies[0].rows) {
      for(const td of [...tr.cells].slice(1,-1)){
        const value=+bins[index++][measure];
        const weight=Math.log1p(value)/max;
        td.style.backgroundColor="rgba(0,105,94,"+weight+")";
        td.style.color=weight>.57?"white":value?"#172c33":"#637479";
      }
    }
    $("shapeNote").textContent="Of "+count(stats.tables)+" tables, "+count(stats.over_4096)+
      " exceeded 4,096 rows and "+count(stats.over_50000)+" exceeded 50,000. "+
      count(stats.long_wide)+" had at least 25,000 rows and 256 features. "+
      count(stats.at_cap)+" reached both the stage height limit and 512 columns together.";
    $("volume").onchange=()=>sizeCard(code);
  }
  options("sizeTabs",stages,sizeCard,"A");
  table("sources","Generation time by group",["Stage","Group","Accepted","Refused","CPU hours","Spent on refusals"],
    d.producers.map(r=>[r.stage,r.group,count(r.accepted),count(r.refused),decimal(r.cpu_s/3600,2),
      pct(r.refused_cpu_s/r.cpu_s)]));
  const refusalCosts = new Map();
  for (const row of d.refusals) {
    const record = refusalCosts.get(row.reason) || {name:row.reason,count:0,seconds:0};
    record.count += +row.refused;
    record.seconds += +row.cpu_s;
    refusalCosts.set(row.reason,record);
  }
  table("reasons","Costliest refusals",["Reason","Candidates","CPU hours"],
    Array.from(refusalCosts.values()).sort((a,b)=>b.seconds-a.seconds).slice(0,5)
      .map(row=>[row.name,count(row.count),decimal(row.seconds/3600,2)]));
  table("tails","Regression target diagnostics",["Stage","Tasks measured","Maximum |z|","Tasks with |z| > 1,000","Loss at maximum"],
    d.targets.map(r=>[r.stage,count(r.measured),r.max_abs_z?count(Math.round(r.max_abs_z)):"—",
      +r.measured?count(r.over_1k):"—",decimal(r.loss_at_max)]));
  const held=s.production==="HOLD";
  if(d.paired.length){
    $("pairedSection").hidden=false;
    const showPairs=()=>{
      const rows=d.paired.filter(r=>r.task===$("pairedTask").value);
      table("pairedTable","Paired development change",["From","To","Δ loss ratio","Lower","Upper","Better","Tied","Worse"],
        rows.map(r=>[count(r.start),count(r.end),decimal(r.delta,6),decimal(r.lower,6),decimal(r.upper,6),r.better,r.tied,r.worse]));
    };
    $("pairedTask").addEventListener("change",showPairs);
    showPairs();
  }
  const terms={queue_stall:"queue stalls",wait:"input wait",mfu:"active MFU",underfill:"low memory use",peak:"memory limit"};
  $("finding").textContent=(held?"Keep the 50M run on hold. ":"The larger configuration still needs its own qualification. ")+
    stages.map(code=>s.failures[code].length ? "Stage "+code+" missed checks for "+s.failures[code].map(k=>terms[k]).join(", ")+". ":
    "Stage "+code+" passed the measured hardware checks. ").join("");
  if(full && d.pace.length===3){
    $("scale").hidden=false;
    table("runCosts","Medium-model cost scenarios",["Stage","Tables","Model only","Active","Whole worker"],
      d.pace.map(r=>[r.stage,count(r.planned),money(r.model_usd),money(r.active_usd),money(r.worker_usd)]));
    $("runSum").textContent="Across 50M tables the timed worker scenario is "+money(sum(d.pace,"worker_usd"))+
      ". Counting only active time gives "+money(sum(d.pace,"active_usd"))+
      ". Model time alone costs "+money(sum(d.pace,"model_usd"))+".";
    table("demand","Producer demand in accepted tables per second",["Stage","Ideal supply","At 30% MFU","At 50% MFU","30% demand / supply"],
      d.pace.map(r=>[r.stage,decimal(r.capacity,2),decimal(r.demand_30,2),decimal(r.demand_50,2),decimal(r.supply_factor_30,2)+"×"]));
  }
  /*STAGE_VIEW*/
  const moneyStats=el("dl",undefined,"values");
  defs(moneyStats,[["Worker calls",d.attempts.length],["Worker hours",decimal(sum(d.attempts,"worker_seconds")/3600,2)],
    ["Modeled worker cost",money(s.worker_modeled_usd)],["Gross reserved",money(s.reserved_usd)]]);
  $("spending").append(moneyStats);
  $("caution").textContent=(s.version==="rising-million-v4" ? "The $150 ceiling includes $18.05 reserved for three earlier stopped runs. The figures above cover this fresh run alone." : s.version==="rising-million-v3" ? "The $150 ceiling includes $12.09 reserved for two earlier stopped runs. The figures above cover this fresh run alone." : s.version==="rising-million-v2" ? "The $150 ceiling includes $6.05 reserved for the earlier stopped run. The figures above cover this fresh run alone." : "The $" + (s.version==="rising-million-v1" ? "150" : "75") + " ceiling covers the rehearsal.") + " The model multiplies each timed call by the configured GPU, CPU and host memory rates. Reservations include full timeout allowances even for failed starts. Both figures differ from settled billing.";
})();
