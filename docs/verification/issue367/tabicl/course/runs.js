{
  const {populations,combined:all,transfer}=evidence.runs;
  const labels={same:"New graphs from the same generator",unseen:"Subset without repeat inputs",other:"Independent mechanisms",real:"Real development data"};
  const a=-.05,b=.025,pos=v=>100*(v-a)/(b-a);
  const x=v=>signed(v,4);
  const line=([key,val])=>{
    const [lo,hi]=val.interval;
    const style=lo>0?"gain":hi<0?"loss":"mixed";
    return `<div class="changeRun ${style}">
      <div class="changeTitle"><b>${labels[key]} · ${val.count}</b><span>${x(val.change)} &nbsp; [${x(lo)}, ${x(hi)}]</span></div>
      <div class="changeStrip" aria-hidden="true">
        <i style="left:${pos(0)}%"></i>
        <span style="left:${pos(lo)}%;width:${pos(hi)-pos(lo)}%"></span>
        <b style="left:${pos(val.change)}%"></b>
      </div>
    </div>`;
  };
  byId("effectPlot").innerHTML=Object.entries(transfer).map(line).join("")+
     `<div class="effectRuler"><span>−0.050</span><span style="left:${pos(0)}%">0</span><span>+0.025</span></div>`;
  byId("contrastMessage").textContent=`Training on graphs gained ${fixed(transfer.same.change,5)} on new graphs and lost ${fixed(-transfer.real.change,5)} on real data.`;
  byId("repetitionMessage").textContent=`In ${transfer.same.count-transfer.unseen.count} of the graph tasks a query had exactly the same inputs as a labeled row. On the other ${transfer.unseen.count} tasks, the smaller mean advantage had an interval that included zero.`;
  const money=n=>"$"+fixed(n,2);
  byId("attemptSummary").textContent=`We completed ${all.runs} runs from scratch. Each saw four tables per update, for ${num(all.total_views)} table views across the study. The ${all.attempts} reservations totaled ${money(all.modeled_total_usd)}.`;
  const selected=evidence.outcomes?.decision.carry_forward;
  byId("budgetRows").innerHTML=Object.entries(populations).map(([k,p])=>
    `<tr${selected===k?" data-accent":""}><th scope="row">${names[k]}</th><td>${p.attempts}</td><td>${fixed(p.views_per_second,1)}</td><td>${fixed(p.peak_gib,2)}</td><td>${money(p.modeled_total_usd)}</td></tr>`).join("");
  byId("retainedSummary").textContent=`${all.exports} calls exported predictors, ${all.partial} ended with partial checkpoints and ${all.rejected} failed before training.`;
  byId("throughputNote").textContent=`Of the partial calls, ${all.no_progress} saved no new updates. Exporting calls processed ${num(all.measured_views)} views in ${fixed(all.measured_seconds/3600,2)} worker hours after staging. Their combined rate was ${fixed(all.views_per_second,2)} views per second. It excludes time spent on interruptions, so it overstates end-to-end throughput.`;
}
