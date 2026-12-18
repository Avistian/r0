// The search is read-only. All 72 rows were verified when building this reader.
{
  const {rows,sensitivity:summary}=evidence.catalog;
  const best=rows[summary.selected];
  const runner=summary.runner_up?rows[summary.runner_up]:null;
  const controls=["graphShare","sourceShares","recipeBroad","recipeHard","maskShare"].map(byId);
  const componentNames={shape:"Shape",behavior:"Behavior",joint:"Joint",shape_q10:"Shape, 10th percentile",breadth:"Breadth"};
  const weights={shape:.35,behavior:.20,joint:.20,shape_q10:.10,breadth:.15};
  const titles={native:"30/30/30/10",history:"36/36/8/20",equal:"22/22/22/34"};
  const gates=[
    ["typed","Categorical features",5000],["missing","Missing values",800],
    ["narrow","Narrow tables",150],["wide","Wide tables",200],
    ["imbalanced","Imbalanced binary",1334],["simple","One-split binary",166,true],
    ["two_levels","Two-level regression",33,true],["useful","Useful in both checks",1667],
    ["near_duplicate","Replacements",1000]
  ];
  const triples=n=>n<3?0:n*(n-1)*(n-2)/6;
  function showDraw(){
    const hits=Number(byId("hitCount").value),rest=8-hits;
    const miss=triples(rest),good=56-miss;
    byId("hitN").textContent=hits+" of 8";
    byId("hitSet").innerHTML=Array.from({length:8},(_,i)=>
      i<hits?"<span class='hit'>✓</span>":"<span>×</span>").join("");
    byId("hitTriples").textContent=good;
    byId("hitChance").textContent=fixed(100*good/56,1)+"%";
    byId("hitWhy").textContent=rest<3?
      "Fewer than three tables are outside the neighborhood. Every possible triple contains a hit.":
      `Of eight tables, ${rest} are outside the neighborhood. Choosing three from those ${rest} gives ${miss} ${miss===1?"miss":"misses"}. Subtract ${miss} from 56 to get ${good} triples with a hit.`;
  }
  function setPolicy(row){
    const p=row.policy;
    const values=[p.graphs,p.ratio,+p.broad,+p.hard,p.percent];
    controls.forEach((el,i)=>{el.value=String(values[i])});
    showRecipe();
  }
  function showRecipe(){
    const [g,s,b,h,m]=controls.map(el=>el.value);
    const id=`g${g/100}-${s}-b${b}-h${h}-m${m}`;
    const row=rows[id];
    const {policy:p,pools,counts,coverage}=row;
    const title=`${g/100}% graphs · ${titles[s]} · ${p.broad?"broad":"standard"} · ${p.hard?"harder":"moderate"} · ${m}% masks`;
    byId("recipeCaption").textContent=title;
    byId("currentRecipe").textContent=title;
    byId("recipeSources").textContent=`${num(p.graphs)} new graphs, ${num(pools.history||0)} History, ${num(pools["nine-wide"]||0)} Nine-wide, ${num(pools.native||0)} Native and ${num(pools["equal-weight"]||0)} Equal-weight.`;
    byId("contributions").innerHTML=Object.entries(weights).map(([k,w])=>{
      const value=k==="breadth"?row.breadth:Math.min(coverage.classification[k],coverage.regression[k]);
      return `<tr><th scope="row">${componentNames[k]}</th><td>${fixed(value,4)}</td><td>${Math.round(100*w)}%</td><td>${fixed(value*w,5)}</td></tr>`;
    }).join("");
    byId("recipeScore").textContent=fixed(row.score,5);
    const delta=row.score-best.score;
    const blocked=row.violations.length;
    const here=id===summary.selected;
    byId("recipeVerdict").textContent=here?"Selected for training":blocked?
      `Excluded by ${blocked} ${blocked===1?"requirement":"requirements"}`:
      (id===summary.runner_up?"Runner-up":"Eligible alternative");
    byId("recipeDistance").textContent=here?
      (runner?`The next eligible recipe scored ${fixed(runner.score,5)}. The margin was ${fixed(summary.margin,6)}.`:"Only this recipe met every requirement."):
      `The difference from the selected recipe is ${signed(delta,6)}. ${blocked?"The next table shows which checks failed.":"The higher eligible score takes priority. Ties use recipe identifiers."}`;
    const actual={...counts,useful:Math.min(...Object.values(row.tasks).map(t=>t.useful)),
      near_duplicate:Math.min(...Object.values(row.replacements))};
    byId("gateRows").innerHTML=gates.map(([field,label,limit,upper])=>{
      const failed=row.violations.includes(field);
      return `<tr${failed?" data-accent":""}><th scope="row">${label}</th><td>${num(actual[field])}</td><td>${upper?"≤":"≥"} ${num(limit)}</td><td>${failed?"Failed":"Pass"}</td></tr>`;
    }).join("");
  }
  byId("catalogFinding").textContent=`${summary.eligible} of 72 recipes passed all nine checks. The selected recipe scored ${fixed(best.score,5)} on synthetic coverage. We froze it before reviewing corrected development scores.`;
  const flips=Object.keys(summary.omit).filter(k=>summary.omit[k]!==summary.selected);
  byId("weightSensitivity").textContent=(flips.length?
    `Leaving out one component at a time changed the selection in ${flips.length} of five checks (${flips.map(k=>componentNames[k].toLowerCase()).join(", ")}). `:
    "The same recipe led after dropping any one component. ")+
    (summary.equal===summary.selected?"Equal weights also selected it.":"Equal weights selected a different recipe.");
  byId("hitCount").addEventListener("input",showDraw);
  byId("bestRecipe").addEventListener("click",()=>setPolicy(best));
  if(runner)byId("nextRecipe").addEventListener("click",()=>setPolicy(runner));
  else byId("nextRecipe").hidden=true;
  for(const el of controls)el.addEventListener("change",showRecipe);
  setPolicy(best);
  showDraw();
}
