;(()=>{
  const lab=evidence.architecture, next=lab.next, prior=lab.phases.medium, end=lab.phases.extended;
  const get=k=>byId("arch"+k);
  const text=(k,s)=>get(k).textContent=s;
  const sel=k=>get(k).value;
  const pct=(n,d=2)=>fixed(n*100,d)+"%";
  const names={tabicl:"A",axial:"B","latent-row":"C1"};
  const labels={tabicl:"A · Control",axial:"B · Interleaved","latent-row":"C1 · Latent rows"};
  const triplet=(k,rows)=>get(k).innerHTML=rows.map(([t,v])=>`<div>${t}<b>${v}</b></div>`).join("");
  const table=(k,rows)=>get(k).innerHTML=rows.map(([h,...cells])=>
    `<tr><th scope="row">${h}</th>${cells.map(v=>`<td>${v}</td>`).join("")}</tr>`).join("");
  const listen=(keys,fn)=>{
    keys.forEach(k=>get(k).addEventListener("change",fn));
    fn();
  };
  const mix=next.draw;
  triplet("Fresh",[["Fresh sources",num(mix.sources)],["New views per run",num(mix.views)],["Six-run exposures",num(6*mix.views)]]);
  text("Refused",`We requested 3,008 new binary problems. Of ${num(mix.attempts)} attempts, ${num(mix.accepted)} passed and ${num(mix.attempts-mix.accepted)} failed. ${num(3008-mix.accepted)} requests exhausted all 128 attempts. The selection rule combined the eligible results with unused inventory. All six models then saw the same 20,000 views in the order assigned to their seed.`);
  table("MixShift",mix.counts.map(([tag,a,b])=>[tag,num(a),num(b),signed(b-a,0)]));
  text("MixNote",`The quotas fix family, class count and the two common binary groups. They leave room for differences in realized difficulty. All 60,000 training views were distinct even without labels, split or row and column order. Within a new view, ${pct(mix.matches/mix.queries)} of query feature vectors matched a labeled row. Those are two separate checks.`);
  function chart(effect){
    const comparisons=[[.95,effect.ci95],[.9875,effect.family_ci]];
    const low=Math.min(-.002,effect.family_ci[0]), high=Math.max(.012,effect.family_ci[1]);
    const gap=(high-low)*.04;
    const pos=x=>pct((x-low+gap)/(high-low+2*gap),3);
    get("Uncertainty").innerHTML=comparisons.map(([level,[a,b]])=>
      `<div><b>${pct(level,level===.95?0:2)}</b><div class="arch-range" aria-hidden="true">
      <i style="left:${pos(0)}"></i><i style="left:${pos(.01)}"></i>
      <span style="left:${pos(a)};width:${pct((b-a)/(high-low+2*gap),3)}"></span><em style="left:${pos(effect.overall)}"></em></div>
      <code>[${signed(a,5)}, ${signed(b,5)}]</code></div>`).join("");
    text("BoundsNote",`Full panel · The dot marks the 15k lead of ${signed(effect.overall,5)}. The gray line is zero. The orange line is the +0.01000 minimum average gain. Both intervals use the same 10,000 paired resamples.`);
  }
  function changes(){
    const arm=sel("CompareNext"), group=sel("Group"), name=names[arm];
    const v=(phase,key)=>group==="overall"?phase.results[key].overall:phase.results[key].byTask[group];
    const row=(tag,a,b,sign=false)=>[tag,...[a,b].map(x=>(sign?signed:fixed)(x,5)),signed(b-a,5)];
    const a=v(prior,"tabicl"), b=v(end,"tabicl"), c=v(prior,arm), d=v(end,arm);
    table("Diff",[row("A",a,b),row(name,c,d),row(name+" − A",c-a,d-b,true)]);
    const x=next.contrast[arm], diff=d-b-(c-a);
    const explanation=group==="overall"?` The paired 95% interval for this change in lead is [${x.change_in_lead.ci95.map(n=>signed(n,5)).join(", ")}].`:" The promotion rule still uses all three tasks.";
    text("LeadChange",`${name} changed by ${signed(d-c,5)}. Subtract A’s change of ${signed(b-a,5)} to get ${signed(diff,5)} for the change in lead.${explanation}`);
    const result=end.results[arm], influence=x.influence;
    chart(result.effect);
    const reasons={gain:"the 0.01 minimum gain",task_floor:"the −0.02 task floor",memory:"the memory limit",both_seeds:"a positive lead on both seeds",adjusted_lower:"an adjusted lower bound above zero"};
    const missing=Object.entries(result.gate.checks).filter(([,ok])=>!ok).map(([k])=>reasons[k]);
    text("Claim",result.gate.eligible?`${name} qualifies for promotion.`:`${name} falls short of promotion.`);
    text("ClaimReason",`With one dataset omitted at a time, the 15k lead ranges from ${signed(influence.lowest.after_omission,5)} to ${signed(influence.highest.after_omission,5)}. The sign reverses in ${influence.reversals} of 48 cases. `+(missing.length?`Unmet requirements include ${missing.join(", ")}.`:"All five requirements pass."));
  }
  listen(["CompareNext","Group"],changes);
  get("OmitNext").onclick=()=>{
    for(const [k,v] of [["Phase","extended"],["Arm",sel("CompareNext")],["Seed","both"]]){
      get(k).value=v;
      get(k).dispatchEvent(new Event("change"));
    }
    get("Influence").click();
    location.hash="arch-decision";
    get("Omit").focus({preventScroll:true});
  };
  const series=next.probes;
  get("ProbeRun").innerHTML=series.map(({arm,seed},i)=>`<option value="${i}">${labels[arm]} · ${seed}</option>`).join("");
  function monitor(){
    const {events,summary}=series[+sel("ProbeRun")], n=+sel("ProbeN"), task=sel("ProbeTask");
    const readings=events.map(e=>e.buckets.find(r=>r.task===task&&r.rows===n));
    const lower=Math.min(...readings.map(r=>r.skill)),upper=Math.max(...readings.map(r=>r.skill));
    const pad=Math.max(.005,(upper-lower)*.15);
    const bottom=x=>pct((x-lower+pad)/(upper-lower+2*pad),3);
    const chart=get("Checks");
    chart.innerHTML=readings.map((r,i)=>{
      const step=10000+events[i].step;
      return `<button type="button" aria-label="Update ${step}. Synthetic Skill ${fixed(r.skill,5)}"><span>${fixed(r.skill,3)}</span><i><em style="bottom:${bottom(r.skill)}"></em></i><b>${step/1000}k</b></button>`;
    }).join("");
    function show(i){
      [...chart.children].forEach((el,j)=>el.setAttribute("aria-pressed",String(i===j)));
      const r=readings[i],e=events[i],gap=e.scores[task]-events[0].scores[task];
      text("ProbeRead",`Update ${num(e.step+10000)} · ${num(n)} rows · ${r.count} tables. Skill ${fixed(r.skill,5)}, ${task==="regression"?"RMSE":"Brier error"} ${fixed(r.loss,4)}. The selected task changed by ${signed(gap,5)} across all heights. ${e.alerts.includes(task)?"Drop exceeds 0.02.":"No alert on this task."} The vertical scale adjusts to the selected bucket.`);
    }
    [...chart.children].forEach((el,j)=>el.onclick=()=>show(j));
    show(events.length-1);
    triplet("Overhead",[["Six synthetic checks",fixed(summary.synthetic_s,1)+" s"],["Share of worker time",pct(summary.fraction_of_worker)],["15k review on CPU",fixed(summary.fast_cpu_s,1)+" s"]]);
    text("MonitorClock",`The accelerator clock includes the opening check. The development review ran separately on a local CPU. It added no GPU wait here. We recorded ${summary.alerts.length} synthetic checks with an alert in this run. A drop in the screen prompts investigation. The production session blocks on such a drop.`);
  }
  listen(["ProbeRun","ProbeN","ProbeTask"],monitor);
  function longTables(){
    const arm=sel("LongArm"), task=sel("LongTask");
    const cells=[4096,10240,25000,60000].map(n=>{
      const row=n<=10240?end.hardware.find(r=>r.arm===arm&&r.task===task&&+r.rows===n):
        next.boundaries.find(r=>r.arm===arm&&r.classification===(task==="classification")&&r.rows===n);
      const measured=["MEASURED","capacity"].includes(row.status);
      const missing=row.status==="NOT_RUN"?"Skipped":"OOM";
      return [num(n),num(n===60000?48000:n*3/4),...(measured?[fixed(+row.training_s,3)+" s",fixed(+row.inference_s,3)+" s",fixed(+row.peak_gib,2),pct(+row.mfu)]:[missing,"—","—","—"])];
    });
    table("Long",cells);
  }
  listen(["LongArm","LongTask"],longTables);
  table("Times",next.clocks.map(r=>[`${names[r.arm]} · ${r.seed}`,fixed(r.median_ms,1),pct(r.mfu,3),fixed(r.total_rate,2)]));
  const price=0.00085268, goal=50000000;
  text("BudgetRate",`At the screen's modeled $${price} per worker second, 50 million examples require ${fixed(goal*price/1250,2)} views/s at $1,250 or ${fixed(goal*price/900,2)} at $900. Even the fastest worker here delivered only ${fixed(Math.max(...next.clocks.map(r=>r.total_rate)),2)} views/s. This calculation assumes a ready cache, continuous billing and the same worker. A live feeder and a larger curriculum need separate measurements.`);
  const old=lab.costs.medium, add=lab.costs.extended;
  text("CostNext",`Both medium experiments together reserved $${fixed(+old.reserved + +add.reserved,2)} of $50 for ${old.calls+add.calls} attempts. Billing showed $${fixed(+old.posted + +add.posted,2)} across ${old.reported+add.reported} matched attempts when checked. ${add.no_result} reservations returned no result. ${add.cache?"The estimate includes a matching storage charge.":"No separate staging charge was visible."} These amounts can change until the bill settles.`);
})();
