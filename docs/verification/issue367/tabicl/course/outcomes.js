{
  const {outcomes:run,catalog}=evidence;
  const {scores,ranking,contrasts,carry_forward:pick,empirical:top,clear,sensitivity}=run.decision;
  const selection=names[pick],leader=names[top];
  const base="10000";
  const winLabel=clear?"Clear development winner":"Provisional choice";
  const status=top===pick?
    `${leader} led the six recipes at ${fixed(scores[top].macro,5)}.`:
    `${leader} led at ${fixed(scores[top].macro,5)}. It missed the task guard. ${selection} ranked highest among eligible recipes at ${fixed(scores[pick].macro,5)}.`;
  const metricTable=(id,lines)=>{byId(id).innerHTML=lines.join("")};
  const cells=(label,values,accent=false)=>
    `<tr${accent?" data-accent":""}><th scope="row">${label}</th>${values.map(v=>`<td>${v}</td>`).join("")}</tr>`;
  function selectRecipe(target,initial,update){
    const select=byId(target);
    for(const k of ranking)select.add(new Option(names[k],k));
    select.value=initial;
    select.addEventListener("change",update);
  }
  byId("coverChoice").textContent=winLabel+" · "+selection;
  byId("coverReason").textContent=status;
  byId("winnerText").textContent=status+(clear?
    " Both seeds favored it over every alternative and all adjusted intervals excluded zero.":
    " The evidence does not establish a clear winner under the planned rule.");
  metricTable("endpointRows",ranking.map(k=>{
    const row=scores[k],t=row.task;
    return cells(names[k],[minus(t.binary),minus(t.multiclass),minus(t.regression),five(row.macro)],k===pick);
  }));
  const limited=ranking.filter(k=>scores[k].below_guard.length);
  const violations=limited.flatMap(k=>scores[k].below_guard.map(t=>
    `${names[k]} (${tasks[t].toLowerCase()} ${signed(scores[k].task[t]-scores[base].task[t],4)})`));
  byId("guardHeading").textContent=`${6-limited.length} of 6 recipes meet the task guard`;
  byId("guardReason").textContent=limited.length?
    "Task losses beyond the limit include "+violations.slice(0,3).join(", ")+(violations.length>3?` and ${violations.length-3} more. See the table for each task.`:"."):
    "No score fell more than .02 below the control on any task. That alone cannot establish superiority.";
  const gap=run.learning[pick].versus.released;
  byId("goalGap").textContent=`The released predictor scored ${fixed(run.references.released.gain,5)} and the tree scored ${fixed(run.references.tree.gain,5)}. ${selection} minus released TabICLv2 was ${signed(gap.gain,5)} with a paired 95% interval of [${signed(gap.interval[0],5)}, ${signed(gap.interval[1],5)}].`;

  function compareNow(){
    const focus=byId("compareFor").value,adjusted=byId("coverageLevel").value==="family";
    const relevant=contrasts.filter(c=>c.higher===focus||c.lower===focus);
    const rows=relevant.map(c=>{
      const forward=c.higher===focus;
      const limits=adjusted?c.bonferroni.interval:c.interval;
      const name=forward?c.lower:c.higher;
      const sign=forward?1:-1;
      return {label:"vs. "+names[name],gain:sign*c.gain,
        interval:forward?limits:[-limits[1],-limits[0]]};
    });
    byId("contrastTitle").textContent=names[focus]+" minus each alternative";
    byId("contrastCaption").textContent=adjusted?
      "Adjusted intervals · 99.667% per comparison, controlling 15 comparisons":
      "Individual 95% intervals · decision still uses all 15 adjusted comparisons";
    intervals(byId("allIntervals"),rows,5);
    const count=sensitivity.omit_one.carry_forward[focus]||0;
    const draws=sensitivity.resample.carry_forward[focus]||0;
    byId("sensitivityRead").textContent=`After the task guard, ${names[focus]} ranked first in ${count} of 48 leave-one-out panels and ${num(draws)} of 10,000 resampled panels. These counts describe sensitivity to this panel. They cannot predict how often a recipe will win on new data.`;
  }
  const shortMetrics=[
    ["imbalanced","rare_recall","Minority recall ↑",true],
    ["imbalanced","other_recall","Majority recall ↑",true],
    ["binary","auc","Binary ROC AUC ↑"],
    ["binary","brier","Binary Brier ↓"],
    ["binary","ece","Binary calibration error ↓"],
    ["multiclass","accuracy","Multiclass accuracy ↑",true],
    ["multiclass","log_loss","Multiclass log loss ↓"],
    ["regression","normalized_rmse","Relative RMSE ↓"],
    ["regression","coverage90","90% coverage",true]
  ];
  function diagnosis(){
    const focus=byId("diagnosticFor").value;
    byId("diagTitle").textContent="Focus · "+names[focus];
    metricTable("diagnosticRows",shortMetrics.map(([task,what,label,rate])=>
      cells(label,[focus,base,"released"].map(k=>{
        const value=run.diagnostics[k][task][what];
        return rate?fixed(100*value,2)+"%":fixed(value,4);
      }),what==="rare_recall")));
    const ref=focus===base?"released":base;
    const d=run.metric_differences[focus][ref].imbalanced.rare_recall;
    byId("rareComparison").textContent=`${names[focus]} minus ${ref==="released"?"released TabICLv2":"the control"} was ${signed(100*d.delta,2)} percentage points. The individual 95% interval was [${signed(100*d.interval[0],2)}, ${signed(100*d.interval[1],2)}]. The two seed differences were ${d.per_seed.map(x=>signed(x*100,2)).join(" and ")} points.`;
  }
  metricTable("seedRows",ranking.map(k=>{
    const r=run.learning[k];
    return cells(names[k],[minus(r.halfway.gain),...scores[k].per_seed.map(x=>minus(x)),signed(r.second_half.gain,4)],k===pick);
  }));
  const secondary=pick===base?ranking.find(k=>k!==base):pick;
  const topics={categorical:"Categorical",numeric:"Numeric",missing:"Missing",wide:"Wide",imbalanced:"Imbalanced binary",other_binary:"Other binary"};
  byId("sliceTitle").textContent=names[secondary]+" by subset";
  metricTable("sliceRows",Object.entries(topics).map(([field,label])=>{
    const subset=scores[secondary].slices[field];
    return cells(label,[subset.datasets,...subset.per_seed.map(x=>signed(x,4)),signed(subset.gain,4)]);
  }));
  byId("sliceNote").textContent=(pick===base?
    "The control remains the choice. This comparison uses the highest-scoring alternative. ":"")+
    "The corrected seeds share their physical training tables. They measure sensitivity to initialization and order, without measuring variation from new source draws.";
  byId("applyTitle").textContent=selection;
  byId("applyReason").textContent=`${winLabel} at ${fixed(scores[pick].macro,5)} mean skill. The proportions below describe one 10,000-table run. Each physical table supplies four views, each with 768 labeled rows and 256 queries.`;
  const detail=catalog.decision.populations[pick];
  const allocation=pick===base?{native:2500,history:2500,"nine-wide":2500,"equal-weight":2500}:
    pick==="typed"?{fresh:10000}:detail.profile.pools;
  const graphs=["fresh","supplement","wide","rare"].reduce((n,k)=>n+(allocation[k]||0),0);
  const sourceNames={graphs:"New graphs",history:"History","nine-wide":"Nine-wide",native:"Native","equal-weight":"Equal-weight"};
  metricTable("sourceAllocation",Object.entries(sourceNames).map(([key,title])=>{
    const n=key==="graphs"?graphs:allocation[key]||0;
    return cells(title,[num(n),fixed(n/100,2)+"%",num(n*4)]);
  }));
  byId("recipeIdentity").textContent=pick===base?
    "The original control uses two different physical draws. Its recipe is a quarter from each older source. It keeps the original task distribution and categorical declarations.":
    `The two seeds share the same 3,334 binary, 3,333 multiclass and 3,333 regression tables. ${pick==="search"?"Search recipe "+catalog.sensitivity.selected+". ":""}The training index starts with ${(pick==="typed"?catalog.decision.original_index:detail.index_sha256).slice(0,16)}.`;
  selectRecipe("compareFor",pick,compareNow);
  selectRecipe("diagnosticFor",secondary,diagnosis);
  function referenceGap(){
    const target=byId("gapTarget").value,recipe=byId("gapRecipe").value;
    const result=evidence.hindsight,limits=result.hindsight;
    const score=result.references[target],delta=limits.dataset_seed.macro-score;
    const ref=target==="released"?"released TabICLv2":"the boosted tree";
    const options=[
      ["One recipe for all",result.fixed_score],
      ["Recipe per task",limits.task.macro],
      ["Recipe per dataset",limits.dataset.macro],
      ["Recipe and seed per dataset",limits.dataset_seed.macro]
    ];
    byId("targetScore").textContent=fixed(score,5);
    metricTable("boundRows",options.map(([label,value],i)=>
      cells(label,[fixed(value,5),signed(value-score,5)],i===3)));
    const best=limits.dataset_seed;
    const direction=delta<0?"below":delta>0?"above":"level with";
    byId("gapFinding").textContent=`Picking both recipe and seed after seeing the answers adds ${fixed(best.macro-result.fixed_score,5)} over the best fixed recipe. This puts mean skill ${direction} ${ref}. All 12 runs still score lower on ${best.below[target]} of 48 datasets.`;
    const c=result.comparisons[recipe][target];
    const range=c.simultaneous.map(v=>signed(v,5)).join(", ");
    byId("fixedGap").textContent=`${names[recipe]} minus ${ref} was ${signed(c.mean,5)} with an adjusted interval of [${range}]. Both seeds beat the reference on ${c.wins_both} of 48 datasets.`;
  }
  selectRecipe("gapRecipe",pick,referenceGap);
  byId("gapTarget").addEventListener("change",referenceGap);
  referenceGap();
  function evaluationMix(){
    const pct=byId("importance").valueAsNumber,t=pct/100;
    const weights=[29,7,12].map(n=>(1-t)/3+t*n/48);
    const weighted=k=>(1-t)*scores[k].macro+t*sensitivity.each_dataset[k];
    const eligible=ranking.filter(k=>scores[k].below_guard.length===0);
    const best=Math.max(...eligible.map(weighted));
    const leaders=eligible.filter(k=>weighted(k)>=best-1e-12);
    const labels=["Binary","Multiclass","Regression"];
    byId("weightRule").textContent=`${100-pct}% equal tasks · ${pct}% equal datasets`;
    byId("weightShares").textContent=weights.map((w,i)=>labels[i]+" "+fixed(w*100,1)+"%").join(" · ");
    metricTable("weightRows",ranking.map(k=>cells(names[k],
      [fixed(scores[k].macro,5),fixed(weighted(k),5),signed(weighted(k)-weighted(base),5)],
      leaders.includes(k))));
    byId("weightChoice").textContent=(leaders.length>1?"Eligible tie · ":"Eligible leader · ")+leaders.map(k=>names[k]).join(", ");
    const ratio=(weights[1]/7)/(weights[0]/29);
    byId("leverage").textContent=`A multiclass dataset now has ${fixed(ratio,2)} times the weight of a binary dataset. The original decision remains ${selection}.`;
  }
  byId("importance").addEventListener("input",evaluationMix);
  evaluationMix();
  byId("coverageLevel").addEventListener("change",compareNow);
  compareNow();
  diagnosis();
  let width=0;
  new ResizeObserver(items=>{
    const now=items[0].contentRect.width;
    if(now!==width){width=now;compareNow()}
  }).observe(byId("allIntervals"));
  window.addEventListener("beforeprint",compareNow);
  window.addEventListener("afterprint",compareNow);
}
