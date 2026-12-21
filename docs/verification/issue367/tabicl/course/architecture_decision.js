;(()=>{
  const lab=evidence.architecture, medium=lab.phases.medium;
  const item=k=>byId("arch"+k);
  const write=(id,t)=>item(id).textContent=t;
  const sel=id=>item(id).value;
  const listen=(id,fn)=>item(id).addEventListener("change",fn);
  const triplet=(id,values)=>{
    item(id).innerHTML=values.map(([k,v])=>`<div>${k}<b>${v}</b></div>`).join("");
  };
  const names={tabicl:"A",axial:"B","latent-row":"C1","induced-icl":"C2"};
  const labels={axial:"B · Interleaved","latent-row":"C1 · Latent rows","induced-icl":"C2 · Compressed"};
  const pct=(n,d=2)=>fixed(n*100,d)+"%";
  const sum=xs=>xs.reduce((a,b)=>a+b,0);
  const average=(rows,col)=>mean(rows.map(r=>+r[col]));
  const kinds=["binary","multiclass","regression"];
  function exposures(){
    const n=lab.distinct.training;
    triplet("SourceCount",[
      ["Views processed",num(n*Number(sel("Reuse")))],
      ["Distinct inputs",num(lab.distinct.features_only.unique)],
      ["Physical sources",num(n/4)]
    ]);
  }
  listen("Reuse",exposures);
  exposures();
  item("Overlap").innerHTML=[
    ["Training",lab.overlap.training.tasks,"matches"],
    ["Monitors",lab.overlap.monitor.tasks,"matches"],
    ["Development",lab.unseen.counts,"matched"]
  ].map(([label,rows,key])=>{
    const total=sum(Object.values(rows).map(r=>r.queries));
    const hits=sum(Object.values(rows).map(r=>r[key]));
    return `<tr><th scope="row">${label}</th><td>${num(total)}</td><td>${num(hits)}</td><td>${pct(hits/total)}</td></tr>`;
  }).join("");
  const reduced=Object.keys(medium.results).map(arm=>{
    const rows=lab.unseen.results.filter(r=>r.arm===arm&&r.step===10000);
    return `${names[arm]} ${fixed(average(rows,"unseen"),5)}`;
  });
  write("Novel",`After removing exact matches from development queries, the scores at 10,000 updates are ${reduced.join(", ")}. This sensitivity check keeps the original fitted model and all 48 datasets.`);
  const p=lab.projection, o=p.observed;
  write("Project",`The screened generation trial delivered ${num(o.tables)} tables from ${num(o.distinct_graphs)} graph fits, ${num(o.reused)} additional draws and ${num(o.equal)} Equal-weight tables. It recorded ${num(o.refused)} refusals. Applying the measured rates to ${num(p.sizes.A)} stage A slots and counting B and C as fresh gives ${num(p.fresh)} graph fits, ${num(p.reuse)} later draws and ${num(p.equal)} Equal-weight deliveries in ${num(p.total)} planned positions. This is a projection.`);
  const score=(r,col)=>{
    const x=+r[col], y=+r.simple;
    return x+y?(y-x)/(x+y):0;
  };
  const delta=(r,arm,seed)=>score(r,arm+"_"+seed)-score(r,"tabicl_"+seed);
  const perDataset=(r,arm)=>sel("Seed")==="both"?
    mean([delta(r,arm,"36701"),delta(r,arm,"36702")]):delta(r,arm,sel("Seed"));
  function updateOmission(){
    const arm=sel("Arm"), phase=lab.phases[sel("Phase")], omitted=sel("Omit");
    const rows=phase.rows.map(r=>({...r,gain:perDataset(r,arm)}));
    const macro=id=>mean(kinds.map(t=>average(rows.filter(r=>r.task===t&&r.number!==id),"gain")));
    const all=macro("0"), limited=macro(omitted);
    const example=rows.find(r=>r.number===omitted);
    triplet("Scores",[["All 48",signed(all,5)],["After omission",example?signed(limited,5):"—"],
      ["Change",example?signed(limited-all,5):"—"]]);
    item("Points").querySelectorAll("button").forEach(b=>b.setAttribute("aria-pressed",String(omitted===b.dataset.omit)));
    write("Example",example?
      `Dataset ${example.number} · ${example.task}, ${example.features} features, ${num(+example.context)} labeled rows, ${num(+example.queries)} queries. Paired differences are ${signed(delta(example,arm,"36701"),5)} and ${signed(delta(example,arm,"36702"),5)}. ${limited*all<0?"Removing this dataset reverses the order.":"The ordering holds for this omission."}`:
      "Choose one dataset or find the largest absolute shift. The other 47 datasets keep their original task group.");
    item("Influence").onclick=()=>{
      const shifts=rows.map(r=>[r.number,Math.abs(macro(r.number)-all)]);
      shifts.sort((a,b)=>b[1]-a[1]);
      item("Omit").value=shifts[0][0];
      updateOmission();
    };
  }
  function compare(){
    const arm=sel("Arm"), phase=lab.phases[sel("Phase")], result=phase.results[arm];
    const abs=Math.max(...phase.rows.map(r=>Math.abs(perDataset(r,arm))));
    const extent=Math.max(.01,Math.ceil(abs*100)/100);
    write("Scale",`Horizontal line = tie. Each column spans −${fixed(extent,2)} to +${fixed(extent,2)}. Higher dots favor ${names[arm]}.`);
    item("Points").replaceChildren(...phase.rows.map(r=>{
      const value=perDataset(r,arm), button=document.createElement("button");
      button.type="button";
      button.dataset.omit=r.number;
      button.title=`Dataset ${r.number} · ${r.task} · ${signed(value,5)}`;
      button.setAttribute("aria-label",button.title);
      button.style.setProperty("--y",`${50-45*value/extent}%`);
      button.style.setProperty("--dot",value>=0?"var(--teal)":"var(--orange)");
      button.innerHTML=`<i></i><span>${r.number}</span>`;
      button.onclick=()=>{
        item("Omit").value=sel("Omit")===r.number?"0":r.number;
        updateOmission();
      };
      return button;
    }));
    const effect=result.effect, ci=effect.ci95, gate=result.gate;
    const checks={gain:"average gain",task_floor:"worst task",memory:"memory",both_seeds:"both seeds",adjusted_lower:"adjusted lower bound"};
    const missing=Object.entries(gate.checks).filter(([,ok])=>!ok).map(([test])=>checks[test]);
    write("Verdict",`${names[arm]} ${fixed(result.overall,5)} versus A ${fixed(phase.results.tabicl.overall,5)} · ${gate.eligible?"eligible":"no promotion"}`);
    write("Interval",`Full panel change ${signed(effect.overall,5)}. Paired 95% interval [${signed(ci[0],5)}, ${signed(ci[1],5)}]. The seed differences are ${effect.per_seed.map(x=>signed(x,5)).join(" and ")}.`);
    if(sel("Phase")==="extended") item("Interval").textContent+=" Adjusted 98.75% interval ["+effect.family_ci.map(x=>signed(x,5)).join(", ")+"].";
    write("GateText",`Task changes are ${kinds.map(t=>`${t} ${signed(effect.by_task[t],5)}`).join(", ")}. `+
      (missing.length?`Failed checks include ${missing.join(", ")}.`:"All promotion checks pass."));
    updateOmission();
  }
  function choices(){
    const phase=lab.phases[sel("Phase")], prev=sel("Arm");
    item("Arm").innerHTML=Object.keys(labels).filter(a=>a in phase.results).map(k=>`<option value="${k}">${labels[k]}</option>`).join("");
    item("Arm").value=prev in phase.results?prev:"latent-row";
    compare();
  }
  item("Omit").innerHTML='<option value="0">Keep all 48</option>'+medium.rows.map(r=>`<option value="${r.number}">${r.number} · ${r.task}</option>`).join("");
  listen("Phase",choices);
  listen("Arm",compare);
  listen("Seed",compare);
  listen("Omit",updateOmission);
  choices();
  const timeline=[0,5000,10000].map(step=>[step,medium.progress[step]]);
  timeline.push([12500,lab.phases.extended.progress[2500]],[15000,lab.phases.extended.progress[5000]]);
  item("LearningHead").innerHTML="<th>Layout</th><th>Parameters</th>"+timeline.map(([step])=>`<th>${num(step)}</th>`).join("");
  item("Learning").innerHTML=Object.keys(medium.results).map(arm=>{
    const n=sum(Object.values(medium.params[arm]));
    return `<tr><th scope="row">${names[arm]}</th><td>${fixed(n/1e6,3)}M</td>${timeline.map(([,row])=>`<td>${fixed(row[arm],5)}</td>`).join("")}</tr>`;
  }).join("");
  write("Historical",`A historical wider r0 control scored ${fixed(lab.reference["paper-10000"].overall,5)} at 10,000 updates and released TabICLv2 scored ${fixed(lab.reference.released.overall,5)}. They provide scale context. They are outside the paired architecture decision.`);
  function systems(){
    const arm=sel("Hardware");
    const fit=medium.training.filter(r=>r.arm===arm);
    const test=medium.hardware.find(r=>r.arm===arm&&r.rows==="10240"&&r.task===sel("Specialist"));
    const seconds=sum(fit.map(r=>+r.train_s));
    const flops=sum(fit.map(r=>Number(r.forward_flops)));
    const rate=sum(fit.map(r=>+r.views))/seconds;
    triplet("System",[
      ["Training · views/s",fixed(rate,2)],
      ["Training · MFU",pct(3*flops/(seconds*312e12),3)],
      ["Wide peak · GiB",fixed(test.peak_gib,2)]
    ]);
    write("Throughput",`For the 10k run, divide three times the forward FLOPs by total training seconds across seeds and by the A100 BF16 peak of 312 TFLOP/s. The ${sel("Specialist")} check at 10,240 × 512 takes ${fixed(test.training_s,3)} s per update. The 30% MFU floor is still unmet.`);
    const phase=sel("CutoffStep"), extended=phase==="extended";
    const metrics=lab.phases[phase].minority.filter(r=>r.arm===arm);
    const cutoffs=extended?lab.after_cutoffs:lab.thresholds;
    item("Rare").innerHTML=["default","context"].map(rule=>{
      const rows=cutoffs.filter(r=>r.step===(extended?"5000":"10000")&&r.arm===arm&&r.rule===rule);
      return `<tr><th scope="row">${rule==="default"?"Larger probability":"Above context rate"}</th>${["recall","false_positive_rate","positive_call_rate"].map(k=>`<td>${pct(average(rows,k))}</td>`).join("")}</tr>`;
    }).join("");
    write("Auc",`${names[arm]} at ${extended?"15,000":"10,000"} updates has a mean ROC AUC of ${fixed(average(metrics,"roc_auc"),3)}. The looser cutoff exchanges more false positives for higher recall. The false positive rate uses actual negatives as its denominator. This is a retrospective check. Choose an operating point with independent validation data and explicit costs.`);
  }
  listen("Hardware",systems);
  listen("Specialist",systems);
  listen("CutoffStep",systems);
  systems();
  const cost=lab.costs.medium;
  write("Cost",`The medium screen through 10k tied up $${fixed(cost.reserved,2)} of a $50 limit. The billing export matches ${cost.reported} of ${cost.calls} attempts and shows $${fixed(cost.posted,2)} so far. The reserved maximum includes failure risk. Posted amounts can still change.`);
})();
