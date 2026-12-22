"use strict";
function showRamp({$,D,n,nf,money,ratio,node,facts,table}){
  const {results,waits,seconds}=D.delayed;
  const laws=Array.from(new Set(results.map(r=>r.law)));
  const templates=results.filter(r=>r.law==="Linear");
  const title=q=>q.stages.map(p=>Number((p.tables/500000).toFixed(4))).join(" / ");
  const counts=q=>q.stages.map(p=>n(p.tables)).join(" / ");
  const pretty=x=>x>=1e6?nf(x/1e6,2)+"M":n(x);
  const pctChange=(a,b)=>a===b?"the same number of":a>b?ratio(a/b-1)+" more":ratio(1-a/b)+" fewer";
  const sign=x=>(x>0?"+":"")+nf(x,5);
  table("review-savings",["Rehearsal","A wait","B wait","C wait","Total","Est. bill reduction"],
    ["control","rising"].map(arm=>{
      const r=waits.filter(w=>w.arm===arm);
      const total=k=>r.reduce((z,p)=>z+p[k],0);
      return [arm==="control"?"Control":"Rising",...r.map(p=>nf(p.seconds/60,1)+" min"),
        nf(total("seconds")/60,1)+" min",money(total("bill"))];
    }));
  for (const law of laws)node("option",law,$("ramp-law")).value=law;
  for (const q of templates)node("option",title(q),$("ramp-split")).value=title(q);
  $("ramp-law").value="Late A, quadratic B/C";
  $("ramp-split").value="98.6 / 1 / 0.4";
  function bars(q){
    const container=$("ramp-bands");
    container.replaceChildren();
    for(const s of q.stages){
      const row=node("div",null,container);
      row.className="period-row";
      node("strong","Stage "+s.stage,row);
      const bar=node("div",null,row);
      bar.className="periods";
      const names=["Opening","Second","Third","Final"];
      const txt=[];
      for(const [i,t] of s.phases.entries()){
        const piece=node("span",t/s.tables>=.145?ratio(t/s.tables).replace(".00",""):"",bar);
        piece.style.flexGrow=String(t);
        const label=(s.phases.length===1?"Control":names[i])+" · "+n(t)+" examples";
        piece.title=label;
        txt.push(label);
      }
      bar.setAttribute("role","img");
      bar.setAttribute("aria-label",txt.join(", "));
      node("span",pretty(s.tables),row);
    }
    $("ramp-band-text").textContent="Light to dark shows progression through the original periods. "+
      "The 200 exact C examples are counted separately from the bars. A / B / C totals are "+counts(q)+".";
  }
  function draw(){
    const law=$("ramp-law").value, share=$("ramp-split").value;
    const pool=results.filter(q=>title(q)===share);
    const q=pool.find(v=>v.law===law),base=pool[0],previous=templates[0];
    const budget=+$("ramp-limit").value,limit=.9*budget;
    const summarize=x=>x<=limit?"Fits + reserve":x<=budget?"Thin margin":"Over";
    facts("ramp-facts",[["Larger model estimate",money(q.larger)],["Smaller model estimate",money(q.small)],
      ["≤1,024 rows, ≤64 features",pretty(q.cheap)],[">50,000 rows",n(q.over_50000)]]);
    const gap=limit-q.larger;
    $("ramp-budget").textContent="With 10% held back, "+money(limit)+" is available. "+
      "This estimate is "+money(Math.abs(gap))+(gap>=0?" below":" above")+" that limit. "+
      "At this split, the linear estimate is "+money(base.larger)+". "+
      "Switching profiles at this split "+(base.larger>=q.larger?"saves ":"adds ")+money(Math.abs(base.larger-q.larger))+".";
    bars(q);
    table("ramp-breakdown",["Stage","Mean rows","Mean width","Updates¹","Small-model wait¹","Larger est.","At 30% MFU","15% slower"],
      q.stages.map(s=>[s.stage,n(s.rows/s.tables),nf(s.features/s.tables,1),n(s.steps),ratio(s.wait),
        money(s.larger),money(s.faster),money(s.slow)]));
    const a=q.stages[0];
    $("ramp-pressure").textContent="¹ A would spend about "+n(a.early_steps)+" of "+n(a.steps)+
      " projected small-model updates in its opening period. Wait reweights the observed small-model clocks, "+
      "excluding the exact C block. At 30% active MFU the larger model would need "+nf(a.at_30_tps,1)+
      " tables/s in A. The measured CPU work implies "+nf(a.supply_tps,1)+
      " tables/s at perfect utilization, enough for at most "+ratio(Math.min(1,a.input_ceiling))+
      " sustained MFU. The larger model’s wait still needs a live measurement.";
    table("ramp-laws",["Ramp","Small model","Larger est.","15% slower","Mean cells","Long + wide","Budget"],
      pool.map(v=>[v.law,money(v.small),money(v.larger),money(v.slow),n(v.cells/5e7),n(v.long_wide),summarize(v.larger)]));
    table("ramp-shares",["A / B / C (%)","Larger est.","At 30% MFU",">4,096 rows",">25k rows",">50k rows","Long + wide","Budget"],
      results.filter(v=>v.law===law).map(v=>[title(v),money(v.larger),money(v.faster),n(v.over_4096),
        n(v.over_25000),n(v.over_50000),n(v.long_wide),summarize(v.larger)]));
    $("ramp-exposure").textContent="This split gives "+n(q.equal)+" Equal-weight examples. "+
      "Compared with linear 90 / 7 / 3, it has "+pctChange(q.over_25000,previous.over_25000)+
      " examples above 25,000 rows and "+pctChange(q.long_wide,previous.long_wide)+" long and wide examples.";
    const observed=D.differences.find(r=>r.earlier==="control"&&r.later==="rising"&&r.task==="macro"&&+r.after===1000000);
    $("ramp-quality").textContent="At one million tables, the measured 4k loss difference was "+
      sign(observed.delta)+" (rising minus control, paired 95% interval "+sign(observed.lower)+" to "+sign(observed.upper)+
      "). Smaller is better. The split, shapes, batcher and optimizer also changed between those runs. "+
      "We can quantify how much practice changes. Neither run measures the quality of this new plan.";
    $("ramp-extreme").textContent="The earlier A100 measured "+nf(seconds,2)+
      " active seconds per table for 30 examples at exactly 60,000 × 512. The 200 reserved training examples add "+
      money(q.exact_usd)+" of active work at that rate before subtracting the tables they replace. "+
      "This uses a previous AdamW test as a proxy for both sizes. All other C examples still use variable shapes.";
  }
  for(const key of ["ramp-law","ramp-split","ramp-limit"])$(key).addEventListener("change",draw);
  draw();
}
