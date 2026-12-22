"use strict";
function showProducerCosts({$, D, n, nf, ratio, add, table}) {
  const title={
    "typed-rare":"Typed · rare binary",
    "typed-other":"Typed · other binary",
    "typed-multi":"Typed · multiclass",
    "typed-regression":"Typed · regression",
    equal:"Equal-weight", native:"Native", history:"History", "nine-wide":"Nine-wide"
  };
  const phases = D.rising.phases;
  const early = phases[0];
  const gain = Math.max(0, 0.95 * early.learner / early.capacity - 1);
  $("early-wait").textContent="The first "+n(early.end)+" tables account for "+
    ratio(early.share_of_wait)+" of input wait in Stage A. At the observed model speed, "+
    "approaching the 5% wait limit in that period requires at least "+ratio(gain)+
    " more supply than the optimistic CPU estimate. Queuing and transfers can raise that requirement.";
  table("ramp-timing",["Stage A tables","Batch cap","Mean rows","Mean predictors","65–72 GiB",
    "Wait s","Input wait","Learner tables/s","CPU capacity/s"],
    phases.map(r=>[n(r.start+1)+"–"+n(r.end),r.cap===null?"By shape":n(r.cap),
      n(r.rows),nf(r.width,2),ratio(r.fill),nf(r.wait_s,1),ratio(r.wait_fraction),
      nf(r.learner,1),nf(r.capacity,1)]));
  $("ramp-clock").textContent="The cap limits tables in each microbatch after sizing it for memory. "+
    "The GiB column is the share of microbatches in the fill band. Learner demand excludes wait. "+
    "CPU capacity assumes perfect sharing of the accepted and refused work across "+
    n(D.rising.timings[0].workers)+" producers. Shapes and CPU hosts varied too. "+
    "A drop in wait can reflect a slower learner on larger tables.";
  function render() {
    const run=D[$("cost-arm").value];
    const wanted=r=>r.stage===$("cost-stage").value;
    const slots=run.roles.filter(wanted).sort((a,b)=>b.cpu_s-a.cpu_s);
    const top=slots.slice(0,2);
    const x=run.exposure.find(wanted);
    const target=x.to_limit_s>0
      ? "Reaching 5% input wait would require cutting "+nf(x.to_limit_s,2)+" seconds."
      : "This stage spent 5% or less of its active time waiting for inputs.";
    $("wait-story").textContent="Across "+n(x.windows)+" windows, waiting for the last batch took "+
      nf(x.last_s,3)+" of "+nf(x.queue_s,3)+" seconds of queue time. "+target+
      " If every last batch were ready on time, input wait would be "+ratio(x.no_final_wait)+
      ". That calculation subtracts those seconds from both waiting and active time. It keeps all other waits, transfer time and model time fixed.";
    $("slot-story").textContent=top.map(r=>title[r.role]).join(" and ")+" together accounted for "+
      ratio(add(top,"share"))+" of the tables and "+ratio(add(top,"cpu_fraction"))+" of the CPU time.";
    table("slot-time",["Requested group","Accepted","Table share","CPU share","Proposals per slot","CPU on refusals","Median s","P99 s","Most refusals"],
      slots.map(r=>[title[r.role],n(r.accepted),ratio(r.share),ratio(r.cpu_fraction),
        nf(1+r.refused/r.accepted,2),ratio(r.refused_cpu_s/r.cpu_s),nf(r.median_s,2),nf(r.p99_s,2),n(r.max_refusals)]));
    table("host-time",["Stage tables","CPU","Mean cells","CPU s / table","Active tables/s","Input wait","Active MFU"],
      run.hosts.filter(wanted).map(r=>[n(r.start+1)+"–"+n(r.end),r.isa,n(r.mean_cells),nf(r.cpu_s/r.tables,3),nf(r.tps,2),ratio(r.wait_fraction),ratio(r.active_mfu)]));
  }
  $("cost-arm").onchange=render;
  $("cost-stage").onchange=render;
  render();
}
