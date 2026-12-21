;(()=>{
  const watch=evidence.architecture.monitoring;
  const get=id=>byId("arch"+id);
  const title={tabicl:"A · Control",axial:"B · Interleaved","latent-row":"C1 · Latent rows"};
  const tasks={binary:"Binary",multiclass:"Multiclass",regression:"Regression"};
  const series=watch.checks;
  const keys=Object.keys(tasks);
  const names=["Fast","Stage A","Stage B","Stage C"];
  const scopes=watch.scopes;
  const chart=get("History");
  const source=get("MonitorRun"), scenario=get("Scenario");
  source.innerHTML=series[0].map((r,i)=>`<option value="${i}">${title[r.arm]} · ${r.seed}</option>`).join("");
  const pick=(data,index)=>{
    const current=data[index];
    const seen=data.slice(0,index+1);
    let streak=0, best=seen[0], stopped=false;
    for(let i=1;i<seen.length;i++){
      const point=seen[i];
      streak=point.loss>seen[i-1].loss?streak+1:0;
      if(point.loss<best.loss)best=point;
      if(streak>=2)stopped=true;
    }
    [...chart.children].forEach((el,i)=>el.setAttribute("aria-pressed",String(index===i)));
    get("Safety").innerHTML=[
      ["Consecutive rises",streak],["Best update",num(best.step)],["Next update",stopped?"Stop":"Continue"]
    ].map(([label,value])=>`<div>${label}<b>${value}</b></div>`).join("");
    const origin=current.real?"Recorded check":"Practice example";
    const why=streak>=2?"Loss rose twice in a row. Do not advance to the next update.":
      streak?"One increase triggers a warning. A tie or a lower loss at the next check clears it.":
      index===0?"Store this as the first reference.":"Loss held steady or fell. The streak is zero.";
    get("StopReason").textContent=`${origin} at update ${num(current.step)}. ${why}${current.real?"":" Only the relative loss is simulated. There are no measured task results for this point."}`;
    get("TaskReview").hidden=!current.real;
    if(!current.real)return;
    const r=current.real.fast;
    get("MonitorScores").innerHTML=keys.map(t=>{
      const row=r.by_task[t];
      const err=t==="regression"?"RMSE "+fixed(row.rmse,2):"Log loss "+fixed(row.log_loss,4);
      const second=t==="regression"?"R² "+fixed(row.r2,4):"Norm. accuracy "+fixed(row.normalized_accuracy,4);
      return `<tr><th scope="row">${tasks[t]}</th><td>${err}</td><td>${second}</td><td>${fixed(row.relative_loss,4)}</td></tr>`;
    }).join("");
    get("ReviewTime").textContent=`${num(r.datasets)} datasets × ${r.splits} splits × ${r.queries} queries · ${fixed(r.seconds,1)} seconds on the local CPU. Accuracy above uniform guessing is divided by the remaining headroom. Compare regression tasks using relative loss because their target units differ.`;
  };
  function render(){
    const data=series.map(batch=>batch[+source.value]).map(real=>({step:real.step,loss:real.fast.loss,real}));
    const end=data[data.length-1];
    const deltas={observed:[],rise:[.02,.04],tie:[.02,.02,.04],recover:[.02,-.01]};
    deltas[scenario.value].forEach((v,i)=>data.push({step:end.step+5000*(i+1),loss:end.loss+v}));
    const peak=Math.max(...data.map(x=>x.loss));
    chart.innerHTML=data.map((point,i)=>{
      const label=point.step===0?"Start":point.step/1000+"k";
      return `<button type="button" class="${point.real?"":"arch-future"}" aria-label="${point.real?"Recorded":"Practice"} step ${point.step}, loss ${fixed(point.loss,5)}">
      <span>${fixed(point.loss,3)}</span><i style="--height:${100*point.loss/peak}%"></i><span>${label}</span></button>`;
    }).join("");
    [...chart.children].forEach((el,i)=>el.addEventListener("click",()=>pick(data,i)));
    pick(data,data.length-1);
  }
  source.addEventListener("change",render);
  scenario.addEventListener("change",render);
  render();
  const caps=get("Cap");
  caps.innerHTML=scopes.map((r,i)=>`<button type="button">${names[i]} · ${num(r.context_cap)}</button>`).join("");
  const show=i=>{
    const row=scopes[i];
    [...caps.children].forEach((b,j)=>b.setAttribute("aria-pressed",String(i===j)));
    const totals=i===0?[3,3,3]:[29,7,12];
    let full=0;
    get("Lengths").innerHTML=keys.map((t,j)=>{
      const n=row.full_length[t]||0;
      full+=n;
      return `<span>${tasks[t]}</span><i style="--part:${100*n/totals[j]}%"></i><b>${n} / ${totals[j]}</b>`;
    }).join("");
    const timing=i===0?null:watch.timings[i-1];
    const recorded=timing?` The trained control (15k, seed 36701) took ${fixed(timing.elapsed,1)} seconds on ${timing.threads} CPU threads including handoff.`:` The trained control (15k, seed 36701) took ${fixed(series.at(-1)[0].fast.seconds,1)} seconds for the local scoring pass alone.`;
    const lengthLoss=i===0?"":` The untrained mean loss ratio was ${fixed(row.full_length_relative_loss,3)} at the cap and ${fixed(row.short_length_relative_loss,3)} on shorter datasets. These groups contain different problems.`;
    get("Scope").textContent=`${full} of ${row.datasets} reach the full ${num(row.context_cap)} labeled rows. The other ${row.datasets-full} use all available context. The untrained CPU check took ${fixed(row.with_handoff_s,1)} seconds including handoff. ${recorded.trim()} To decide whether to advance, compare entry and exit weights on this same panel.${lengthLoss}`;
  };
  [...caps.children].forEach((b,i)=>b.addEventListener("click",()=>show(i)));
  show(3);
})();
