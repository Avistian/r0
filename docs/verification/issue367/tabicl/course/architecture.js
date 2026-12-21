;(()=>{
  const lab=evidence.architecture, diag=lab.diagnostic;
  const label={tabicl:"A",axial:"B","latent-row":"C1","induced-icl":"C2"};
  const value=id=>byId("arch"+id).value;
  const write=(id,text)=>byId("arch"+id).textContent=text;
  const listen=(id,change)=>byId("arch"+id).addEventListener("change",change);
  const routes={
    tabicl:["Column 1","Column 2","Row 1","Row 2","Context"],
    axial:["Column 1","Row 1","Column 2","Row 2","Context"],
    "latent-row":["Column 1","Column 2","Slots 1","Slots 2","Context"],
    "induced-icl":["Column 1","Column 2","Row 1","Row 2","Collect","Compress"]
  };
  const prompts={
    tabicl:["A · Preserve separate stages","A labeled column is summarized twice before full within-row attention. Localization makes the first stages easier to inspect. Full row attention can grow costly on wide tables."],
    axial:["B · Let earlier interactions travel down columns","A feature token can carry row information into the second column block. The pooling tokens remain on the row path. Retaining those intermediate states may require more memory."],
    "latent-row":["C1 · Spend fewer updates on wide rows","A small bank of learned vectors reads the full row. It may discard an important interaction. Compare the attention pair counts, then check actual timing and predictive error."],
    "induced-icl":["C2 · Compress the labeled context","Keep every labeled row available for the first lookup. Later blocks use a fixed number of summaries. A rare but decisive example may disappear during compression."]
  };
  // Each rectangle is one schematic token. Geometry stays fixed across changes of width.
  function diagram(kind,last){
    const column=kind==="Column", grid=column||kind==="Row"||kind==="Slots";
    const pooled=kind==="Slots"||last, compressed=kind==="Compress", collect=kind==="Collect";
    const colors=["mesh","teal","orange"];
    const box=(x,y,w,code)=>`<rect x="${x}" y="${y}" width="${w}" height="15" rx="3" fill="var(--${colors[code]})"/>`;
    const tag=(x,y,word)=>`<text x="${x}" y="${y}" font-size="12" fill="var(--ink)">${word}</text>`;
    let svg=tag(7,15,grid?"Feature groups":"Row attention");
    if(grid){
      svg+=tag(218,15,column?"Summary":kind==="Slots"?"Slots":"Pool");
      if(column)svg+=box(217,28,77,2)+`<path d="M132 45 V35 H211" fill="none" stroke="var(--orange)" stroke-width="2"/>`;
    }else if(collect||compressed){
      svg+=tag(7,40,"Slots");
      for(let j=0;j<6;j++)svg+=box(84+36*j,28,31,collect?2:1);
    }
    for(let i=0;i<6;i++){
      const y=49+i*26, query=i===4, context=i<4;
      svg+=tag(7,y+12,context?"Train "+(i+1):query?"Predict":"Other");
      if(grid){
        for(let j=0;j<5;j++){
          const active=column?context&&j===2:query;
          const receiver=query&&!pooled&&!column&&j===2;
          svg+=box(84+j*24,y,20,receiver?2:active?1:0);
        }
        if(!column)for(let j=0;j<4;j++)svg+=box(217+j*20,y,17,query?pooled&&j===0?2:1:0);
      }else svg+=box(84,y,212,query?2:context&&!compressed?1:0);
    }
    byId("archTables").innerHTML=svg;
  }
  let stage=0;
  function show(){
    const layout=value("Layout"), f=Number(value("Width"));
    const steps=routes[layout], name=steps[stage], [kind,n]=name.split(" ");
    const late=n==="2", mixed=layout==="axial"&&late;
    const descriptions={
      Column:["Summarize one labeled feature group",mixed?
        "This group has already exchanged information with its row. The second pass gathers context states only. Each cell then reads the summaries.":
        "Learned vectors first gather labeled examples from a single feature group. Each cell then reads those summaries. The query cannot contribute a key to the gathering step.",
        "32 receivers × 768 context keys per group. The reverse pass uses 32 keys per cell."],
      Row:[late?"Keep just four outputs":"Mix cells inside one row",late?
        "Only the four pooling tokens need outputs in the last row layer. Concatenate them into one 192-dimensional row representation.":
        "Each token reads the feature groups and four pooling tokens of its own row. The orange token also reads its prior state.",
        `${num(late?4:f+4)} receivers × ${num(f+4)} keys = ${num((late?4:f+4)*(f+4))} pairs per row and head.`],
      Slots:[late?"Retain the four pooling states":"Teach sixteen receivers to read a row",
        "Four pooling tokens and twelve learned vectors read one another and the feature tokens. The features stay fixed across the two reads. The highlighted slot also reads itself.",
        `${late?4:16} receivers × ${num(f+16)} keys = ${num((late?4:16)*(f+16))} pairs per row and head.`],
      Context:["Find useful examples","Add the context labels again. Each prediction reads the labeled rows. Earlier context states update using only those same labeled rows. The last layer computes the query outputs.",
        "4 in-context learning blocks. Each query has 768 labeled keys per block."],
      Collect:["Read every labeled example once","The first in-context layer updates both the prediction and a bank of summaries. Each receives information directly from the labeled rows.",
        "512 slots and 256 query receivers × 768 labeled keys."],
      Compress:["Consult the summaries","The next three layers use the compressed prefix as their only keys. A query keeps its own residual state from the direct lookup.",
        "512 keys per query. In the last layer only predictions need outputs."]
    };
    byId("archRoute").querySelectorAll("button").forEach((item,i)=>item.setAttribute("aria-pressed",String(stage===i)));
    ["Caption","Explain","Shape"].forEach((id,i)=>write(id,descriptions[kind][i]));
    write("Hypothesis",prompts[layout][0]);
    write("Risk",prompts[layout][1]);
    diagram(kind,late);
  }
  function route(){
    const chosen=value("Layout");
    stage=({tabicl:2,axial:2,"latent-row":2,"induced-icl":5})[chosen];
    byId("archRoute").replaceChildren(...routes[chosen].map((name,i)=>{
      const b=document.createElement("button");
      b.textContent=name;
      b.onclick=()=>{stage=i;show()};
      return b;
    }));
    show();
  }
  listen("Layout",route);
  listen("Width",show);
  route();
  byId("archPinball").innerHTML=diag.losses.map(r=>{
    const v=fixed(r.pinball,4);
    return `<div><i style="height:${(Number(r.pinball)-.26)*4200}%" title="${num(+r.end)} updates · ${v}"></i><span>${v}</span></div>`;
  }).join("");
  byId("archFailed").innerHTML=diag.rmse.map((r,i)=>`<option value="${i}">${label[r.arm]} · seed ${r.seed}</option>`).join("");
  function diagnose(){
    const r=diag.rmse[+value("Failed")], delta=r.shuffled_error-r.error;
    const shuffled=value("Shuffle")==="shuffled_error";
    const cells=[[shuffled?"Shuffled RMSE":"Original RMSE",fixed(r[value("Shuffle")],7)],
      ["Error increase",shuffled?signed(delta,7):"—"],["Original spread",fixed(r.spread,7)]];
    byId("archCounter").innerHTML=cells.map(([k,v])=>`<div>${k}<b>${v}</b></div>`).join("");
    write("Diagnosis",shuffled?
      (Math.abs(delta)<.000005?"Reassignment barely changes error. The original prediction has almost no spread.":"The reassignment hurts this model. It used the link between the features and the labels.") :
      "RMSE uses targets standardized from context. Spread is the median prediction standard deviation divided by target standard deviation across problems.");
  }
  listen("Failed",diagnose);
  listen("Shuffle",diagnose);
  diagnose();
  write("CollapseCount",diag.collapsed);
  write("After",lab.phases.small.collapsed);
  function checks(){
    const task=value("Task"), reg=task==="regression";
    const trial=method=>diag.pilot[method].metrics[task];
    const limit=reg?.05:.005;
    const tests=[
      ["Constant error − correct error",limit,t=>t.baseline-t.error],
      ["Shuffled error − correct error",limit,t=>t.shuffled-t.error],
      ["Median spread",reg?.1:.02,t=>t.spread]
    ];
    byId("archGate").innerHTML=tests.map(([name,min,fn])=>{
      const result=["muon","scaled"].map(k=>{
        const v=fn(trial(k));
        return `<td class="${v>=min?"hot":"arch-miss"}">${fixed(v,5)} · ${v>=min?"pass":"fail"}</td>`;
      });
      return `<tr><th scope="row">${name}</th><td>${fixed(min)}</td>${result.join("")}</tr>`;
    }).join("");
    write("Unit",`${trial("muon").count} problems. `+(reg?
      "Mean errors use standardized RMSE. Spread measures variation in the prediction relative to variation in the query targets.":
      "Mean errors use the multiclass Brier score. Spread measures how far predictions move from their mean probability vector in total variation."));
  }
  listen("Task",checks);
  checks();
})();
