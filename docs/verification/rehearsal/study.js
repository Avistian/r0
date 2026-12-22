(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const data = JSON.parse($("data").textContent);
  const fmt = (n, digits = 0) => n.toLocaleString("en-US", {minimumFractionDigits:digits, maximumFractionDigits:digits});
  const sum = (rows, key) => rows.reduce((a,x) => a+x[key],0);
  const cap = {A:4096, B:25000, C:60000};
  const titles = {first_30:"First 30%",next_30:"Next 30%",last_40:"Last 40%"};
  let population = 0, arm = "gradual";
  function options(id, choices, chosen, act) {
    for (const [k,v] of choices) {
      const b = document.createElement("button");
      b.textContent = v;
      b.setAttribute("aria-pressed",k===chosen);
      b.addEventListener("click", () => {
        for(const x of $(id).children) x.setAttribute("aria-pressed", x===b);
        act(k);
        draw();
      });
      $(id).append(b);
    }
  }
  const stat = (title, val) => "<div><dt>"+title+"</dt><dd>"+val+"</dd></div>";
  const bar = (name, value) => '<div aria-hidden="true" class="track"><i class="'+name+'" style="width:'+Math.min(100,value*100)+'%"></i></div>';
  function stagePanel(s, rows) {
    let html = '<div class="tier"><header><h3>Stage '+s.stage+'</h3><div>'+fmt(s.tables)+' tables · up to '+fmt(cap[s.stage])+' rows</div></header><div class="times">';
    for(const r of rows.filter(x=>x.stage===s.stage)){
      html+='<div class="period"><small>'+titles[r.phase]+'</small><strong>'+fmt(r.mean_rows)+' × '+fmt(r.mean_width,1)+'</strong>';
      html+=bar("row",r.mean_rows/cap[s.stage])+bar("col",r.mean_width/128);
      html+='<small>'+fmt(100*r.medium_flops/s.medium_flops,1)+'% of stage work</small></div>';
    }
    return html+"</div></div>";
  }
  function budget(){
    const mfu=Number($("mfu").value), limit=Number($("limit").value);
    const idx=Number($("split").value), profile=$("profile").value;
    const base=data[0].projections[idx], alt=data[population].projections[idx];
    const frac=population===0?0:Number($("tilt").value)/100;
    const mix=(a,b)=>a*(1-frac)+b*frac;
    const count=k=>mix(base[k],alt[k]);
    $("mix").hidden=population===0;
    $("part").textContent=fmt(frac*100)+"%";
    $("weighting").textContent=population===0?"All positions retain the current size distribution.":
      fmt(100*frac)+"% use “"+data[population].name+"” in each stage. The remaining "+fmt(100*(1-frac))+"% retain current sizes.";
    if(base.scheduled && frac<1){
      $("weighting").textContent+= frac===0?
        " Counts and work use the complete seeded 50M schedule.":
        " The current-size component uses the complete seeded 50M schedule.";
    }
    const unit=count(profile+"_usd_at_peak");
    $("exposure").innerHTML=base.counts.map((n,i)=>{
      const share=mix(base[profile][i],alt[profile][i])/unit;
      return '<div><b>Stage '+"ABC"[i]+'</b> · '+fmt(n/500000,2)+'% of tables'+
        '<strong>'+fmt(n)+'</strong><span>'+fmt(share*100,1)+'% of work</span></div>';
    }).join("");
    $("projected-coverage").innerHTML=stat("Over 25k rows",fmt(count("over_25000")))+
      stat("Over 50k rows",fmt(count("over_50000")))+
      stat("At least 25k × 256",fmt(count("long_wide")))+stat("Equal-weight tables",fmt(base.equal));
    const cost=unit*100/mfu;
    $("share").textContent=fmt(mfu,1)+"%";
    $("cost").innerHTML='<dl class="facts">'+
      stat("Worker cost","$"+fmt(cost))+
      stat("MFU required",fmt(100*unit/limit,2)+"%")+
      stat("Worker hours",fmt(cost/0.00169196/3600,1))+
      stat("Cost per million","$"+fmt(cost/50,2))+
      '</dl><p class="callout"><strong class="'+(cost>limit?"over":"within")+'">'+ (cost>limit?"Over budget by ":"Remaining before other costs ")+"$"+fmt(Math.abs(cost-limit),2)+'</strong> at this assumed rate. The same scheduled work is charged for either order.</p>';
  }
  function draw(){
    const item=data[population], stages=item.stages;
    const seq=item.schedule.filter(x=>x.arm===arm);
    $("description").textContent="Each pair shows mean rows × predictors. The work shares use the medium model and the real batching rules.";
    $("tiers").innerHTML=stages.map(s=>stagePanel(s,seq)).join("");
    const c=stages[2];
    $("counts").innerHTML=stat("A over 2,048 rows",fmt(stages[0].over_2048))+
      stat("B over 10,000 rows",fmt(stages[1].over_10000))+
      stat("C over 50,000 rows",fmt(c.over_50000))+
      stat("At least 25k × 256",fmt(sum(stages,"long_wide")));
    $("distribution").tBodies[0].innerHTML=seq.map(r=>"<tr><th>"+r.stage+"</th><td>"+titles[r.phase]+"</td>"+
      [r.tables,r.short,r.narrow,r.wide,r.tall_wide,r.steps].map(x=>"<td>"+fmt(x)+"</td>").join("")+"</tr>").join("");
    const progressive = ["mean_rows","mean_width"].every(k => seq.slice(1).every((x,i)=>x[k]>seq[i][k]));
    $("finding").textContent=arm==="shuffled"?"The shuffle has no intentional size ramp. Average size can still vary, especially with just 2,400 tables in C.":progressive?
      "Both averages rise in every phase. This also raises the number of predictors in B and C. Small shapes still occur late.":
      "Table sizes generally rise within stages. Mean width drops when the row ceiling increases. The overall width mix remains fixed.";
    const ratio=sum(stages,"medium_flops")/sum(data[0].stages,"medium_flops");
    $("work").textContent="Across 1M proposed tables, this distribution costs "+fmt(ratio,2)+"× the scheduled dense work of the current medium model. "+fmt(sum(seq,"steps"))+" proposed optimizer updates cover both specialists.";
    budget();
  }
  options("sizes",data.map((d,i)=>[i,d.name]),population,k=>{population=k;});
  options("order",[["shuffled","Shuffled"],["gradual","Gradual"]],arm,k=>{arm=k;});
  data[0].projections.forEach((s,i)=>$("split").add(new Option(s.name,i)));
  $("split").selectedIndex=data[0].projections.length-1;
  $("tilt").addEventListener("input",budget);
  for(const id of ["profile","limit","split"]) $(id).addEventListener("change",budget);
  $("mfu").addEventListener("input",budget);
  draw();
})();
