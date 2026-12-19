{
  const {observed,coverage,stable}=evidence.exposure;
  const keys=["10000","typed","blend","more","pair","search"];
  const first=evidence.outcomes?.decision.carry_forward||"search";
  const row=(name,values,accent=false)=>
    `<tr${accent?" data-accent":""}><th scope="row">${name}</th>${values.map(v=>`<td>${v}</td>`).join("")}</tr>`;
  const rate=(v,n)=>n?fixed(100*v/n,1)+"%":"—";
  const plural=(n,key)=>num(n)+" "+key+(n===1?"":"s");
  function inspectInputs(){
    const focus=byId("observeFor").value,task=byId("observeTask").value;
    const groups=[focus,"10000","dev"].map(k=>observed[k][task]);
    const [current,control,dev]=groups;
    byId("observeTitle").textContent=names[focus]+" · "+tasks[task].toLowerCase();
    const fields=[
      ["Typed categories","categorical_tables"],
      ["Categorical column share","categorical_features","features"],
      ["Over 32 observed levels","tables_above_32"],
      ["New level in queries","with_unseen_level"],
      ["Missing values","with_missing"],
      ["Categories and missing values","categorical_with_missing"],
      ["Wide inputs","wide_above_64"]
    ];
    if(task==="binary")fields.push(["Minority under 20%","below_20pct"],
      ["Minority under 10%","below_10pct"],
      ["Minority under 20% and categories","categorical_below_20pct"]);
    const block=fields.map(([title,key,denominator="tables"])=>
      row(title,groups.map(s=>rate(s[key],s[denominator])),key==="categorical_below_20pct"));
    byId("exposureRows").innerHTML=row("Views or datasets",groups.map(s=>num(s.tables)))+block.join("");
    const [title,key]=task==="binary"?fields.at(-1):fields[5];
    byId("reachTitle").textContent=title;
    byId("reachNote").textContent=`${num(current[key])} of ${num(current.tables)} training views had this combination. The original control had ${num(control[key])} of ${num(control.tables)}. On development data we saw it in ${dev[key]} of ${dev.tables} datasets.`;
  }
  function recheck(){
    const key=byId("stableFor").value,counts=stable[key];
    byId("stabilityTitle").textContent=names[key];
    const lines=Object.entries(counts).map(([task,values])=>row(tasks[task],
      ["useful","hard"].map(k=>num(values[k].confirmed)+" / "+num(values[k].selected))));
    byId("recheckRows").innerHTML=lines.join("");
    const hard=Object.values(counts).map(t=>t.hard);
    const all=hard.reduce((n,x)=>n+x.selected,0),still=hard.reduce((n,x)=>n+x.confirmed,0);
    byId("repeatNote").textContent=all?
      `Of ${plural(all,"table")} selected in the hard range, ${num(still)} stayed there (${rate(still,all)}). A recipe chosen for difficulty can contain easier problems and some with very little predictable signal.`:
      "This recipe had no tables in the hard range on both initial checks.";
  }
  for(const [id,items,update] of [["observeFor",keys,inspectInputs],["stableFor",Object.keys(stable),recheck]]){
    const select=byId(id);
    for(const k of items)select.add(new Option(names[k],k));
    select.value=items.includes(first)?first:"search";
    select.addEventListener("change",update);
    update();
  }
  byId("observeTask").addEventListener("change",inspectInputs);
  byId("anchorRows").innerHTML=keys.map(k=>
    row(names[k],["classification","regression","context"].map(label=>rate(coverage[k][label],1)),k==="search")).join("");
  const ref=coverage.typed,old=coverage["10000"];
  const flip=(ref.classification-old.classification)*(ref.context-old.context)<0;
  byId("anchorCaution").textContent=`The new graphs alone cover ${rate(ref.classification,1)} of historical classification neighborhoods and ${rate(ref.context,1)} of real input neighborhoods. Compare those with ${rate(old.classification,1)} and ${rate(old.context,1)} for the original control. ${flip?"The ordering reverses. ":""}These two tests measure similarity. We still need to score predictions on queries.`;
}
{
  const {reach,passed}=evidence.exposure;
  const labels={"10000-a":"Four equal shares · A","10000-b":"Four equal shares · B",fresh:names.typed,
    blend:names.blend,more:names.more,pair:names.pair,search:names.search};
  const menu=byId("reachRecipe");
  const percent=v=>fixed(v*100,2)+"%";
  const grouping=["classification","regression"];
  const components=["Found in a sample","Missed in a sample, present in the full set","Absent from the full set"];
  const totals=grouping.map(task=>reach[task].search.groups);
  const sum=k=>totals.reduce((s,g)=>s+g[k][0],0);
  const all=sum("complete")+sum("missing");
  const count=Object.keys(labels).filter(k=>passed[k]>0).length;
  const which=count===0?"None":String(count);
  byId("floorNote").textContent=`${which} of the seven training sets (two control draws and five new sets) passed the historical test on any of the 32 panels. The original Native generator passed ${passed.native}. A small sample can miss examples that exist in the full training set.`;
  const rare=sum("missing")||sum("wide")?
    `${num(sum("missing"))} historical anchors had missing values and ${num(sum("wide"))} had more than 64 inputs.`:
    `All ${num(all)} historical anchors had complete inputs and at most 64 features.`;
  byId("poolLimits").textContent=`${rare} Only ${num(sum("narrow"))} had four inputs or fewer. Matching this reference alone would leave important gaps unchecked.`;
  for(const [key,label] of Object.entries(labels))menu.add(new Option(label,key));
  menu.value="search";
  function pool(){
    const k=menu.value;
    const groups=grouping.map(task=>reach[task][k]);
    const split=groups.map(s=>[s.expected,s.full-s.expected,1-s.full]);
    byId("poolTitle").textContent=labels[k];
    byId("poolBars").innerHTML=split.map((rates,i)=>
      `<div class="poolSet"><span>${i?"Regression":"Classification"}</span><div class="poolBar" aria-hidden="true">${rates.map((r,j)=>`<span class="pool${j}" style="width:${r*100}%"></span>`).join("")}</div></div>`
    ).join("");
    byId("poolRates").innerHTML=components.map((label,j)=>
      `<tr><th scope="row"><i aria-hidden="true" class="pool${j}"></i>${label}</th>${split.map(g=>`<td>${percent(g[j])}</td>`).join("")}</tr>`
    ).join("");
    byId("poolSummary").textContent=`The full pool reaches ${percent(groups[0].full)} of classification neighborhoods and ${percent(groups[1].full)} in regression.`;
    const [n,h,f]=groups[0].groups.none;
    byId("poolExample").textContent=`Consider the ${num(n)} classification anchors where every feature had more than ten distinct values. One draw per panel reached ${num(h)} of these. The full pool reached ${num(f)}. The chart above averages probabilities over all possible draws within each panel.`;
  }
  menu.addEventListener("change",pool);
  pool();
}
