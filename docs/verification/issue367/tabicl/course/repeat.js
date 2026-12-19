{
  const repeat=evidence.repeat, {grid,comparison:c,overlap,scores}=repeat;
  const before=evidence.catalog.rows;
  const ordered=Object.keys(before).filter(k=>!before[k].violations.length)
    .sort((a,b)=>before[b].score-before[a].score||(a<b?-1:1));
  const initial=ordered[0], second=c.sensitivity.selected;
  const place=k=>ordered.includes(k)?ordered.indexOf(k)+1:null;
  const select=byId("inspectDraw"), plot=byId("drawScale");
  const shared=ordered.filter(k=>grid[k].rank!==null);
  const position=k=>`calc(${(k-1)/71*100}% + ${12 - 24*(k-1)/71}px)`;
  const tick=(k,x)=>`<span class="drawTick ${x?"drawX":"drawY"}" style="${x?"left":"top"}:${position(k)}">${k}</span>`;
  plot.innerHTML=`<span class="drawGuide">↓ Context only</span><div class="drawPlot">
    ${[1,18,36,54,72].map(n=>tick(n,true)+tick(n,false)).join("")}
    ${shared.map(k=>`<i class="drawMark" style="left:${position(place(k))};top:${position(grid[k].rank)}"></i>`).join("")}
    </div><span class="drawGuide">First draw →</span>`;
  const marks=Array.from(plot.querySelectorAll(".drawMark"));
  const row=(name,values,accent=false)=>`<tr${accent?" data-accent":""}><th scope="row">${name}</th>${values.map(v=>`<td>${v}</td>`).join("")}</tr>`;
  const points=[...ordered,...Object.keys(grid).filter(k=>!place(k))];
  for (const k of points) select.add(new Option(k,k));
  function inspect(){
    const k=select.value, a=place(k), b=grid[k].rank;
    marks.forEach((v,i)=>v.classList.toggle("current",shared[i]===k));
    byId("drawTitle").textContent=k;
    byId("drawChanges").innerHTML=row("First",[a||"—",fixed(before[k].score,5)])
      +row("Context",[b||"—",fixed(grid[k].score,5)]);
    const movement=!a||!b?"A dash marks an ineligible draw. The plot omits this recipe.":
      a===b?"The highlighted recipe kept its rank.":
      `The highlighted recipe moved ${b<a?"up":"down"} ${Math.abs(a-b)} ${Math.abs(a-b)===1?"place":"places"}.`;
    byId("drawMove").textContent=movement+" Score change "+signed(grid[k].score-before[k].score,5)+".";
    plot.setAttribute("aria-label",`${shared.length} recipes ranked in both searches. ${k} ranked ${a||"outside eligibility"} in the first and ${b||"outside eligibility"} in the second.`);
  }
  select.value=initial;
  select.addEventListener("change",inspect);
  inspect();
  byId("drawPairs").textContent=`${c.common} recipes passed both times. Of ${num(c.pairs_compared)} possible pairs, ${num(c.pairs_reversed)} reversed order. The two top-five lists share ${c.top_five_shared} of five places.`;
  byId("drawWinner").textContent=initial===second?"The same recipe led both synthetic searches.":"The synthetic leader changed.";
  byId("drawRanking").textContent=`The second draw selected ${second}. ${initial===second?"":initial+(grid[initial].rank?" ranked "+grid[initial].rank+" this time. ":" fell outside eligibility. ")}We still test the policy chosen on development data in the first comparison.`;
  const chosen=repeat.selected==="search"?initial:names[repeat.selected];
  byId("repeatOverlap").textContent=`We repeated ${chosen}. Of 10,000 tables, ${num(overlap.sources)} share a source with the first draw. We reused ${num(overlap.files)} identical files, with ${num(overlap.same_position)} in the same position in the index.`;
  const ref=scores.vs_control, draw=scores.vs_original;
  const values=(label,r,delta=true)=>row(label,[...r.per_seed,r.gain].map(v=>delta?signed(v,5):fixed(v,5)),!delta);
  byId("repeatGains").innerHTML=values("Skill",scores.final,false)+values("Δ vs control",ref)+values("Δ vs first",draw);
  const limits=r=>"["+r.interval.map(v=>signed(v,5)).join(", ")+"]";
  byId("repeatLimits").textContent=`Paired 95% intervals for the change in skill are ${limits(ref)} against the original equal control and ${limits(draw)} against the first draw of this recipe.`;
  byId("repeatVerdict").textContent=scores.repeated_direction?
    "Both seeds improved on the control and the task check passed.":"The repeat missed at least one of the planned checks.";
  const missed=ref.per_seed.flatMap((v,i)=>v<=0?[i?"B":"A"]:[]);
  const failed=scores.below_guard.map(k=>tasks[k].toLowerCase());
  byId("repeatRule").textContent="Each seed must beat the original equal control, with no task losing more than .02 on average."+
    (missed.length?` The gain was zero or negative for ${missed.length===2?"both seeds":"seed "+missed[0]}.`:"")+
    (failed.length?` The loss exceeded .02 on ${failed.join(", ")}.`:"")+
    " This rule asks whether the direction repeats. It does not require the interval to exclude zero.";
  byId("repeatTasks").innerHTML=Object.entries(tasks).filter(([k])=>k!=="macro").map(([k,label])=>
    row(label,[fixed(mean(scores.final.task[k]),5),signed(mean(ref.task[k]),5),signed(mean(draw.task[k]),5)])).join("");
}
