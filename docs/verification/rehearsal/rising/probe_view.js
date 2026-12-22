"use strict";
function showProbeScores({$, D, arms, name, n, nf, sign, table}){
  const tasks=["binary","multiclass","regression"];
  const counts={1024:[60,60,60],4096:[18,17,17],10240:[6,6,6],60000:[2,2,2]};
  function stageReadings(arm,stage){
    const checks=D[arm].synthetic.filter(q=>q.stage===stage);
    const groups=D[arm].synthetic_sizes.filter(q=>q.stage===stage);
    if(checks.length<2 || +checks[0].stage_updates!==0 || groups.length!==12*checks.length){
      throw Error("Incomplete synthetic checks");
    }
    const panels=checks.map(check=>{
      const panel=groups.filter(q=>+q.stage_updates===+check.stage_updates&&q.tables===check.tables);
      const scores=[];
      for(const rows of Object.keys(counts)){
        for(const [i,t] of tasks.entries()){
          const q=panel.find(x=>x.task===t&&+x.rows===+rows);
          if(!q||+q.count!==counts[rows][i]||!(Math.abs(+q.skill)<=1))throw Error("Changed synthetic bucket");
          scores.push(+q.skill);
        }
      }
      for(const [i,t] of tasks.entries()){
        const mean=(scores[i]+scores[i+3]+scores[i+6]+scores[i+9])/4;
        if(!Number.isFinite(+check[t])||Math.abs(mean-check[t])>1e-7)throw Error("Different synthetic aggregate");
      }
      return scores;
    });
    return {entry:panels[0], exit:panels.at(-1), seen:checks.at(-1).tables};
  }
  function draw(){
    const stage=$("probe-stage").value;
    const pair=arms.map(a=>stageReadings(a,stage));
    $("probe-times").textContent=pair.map((p,i)=>name(arms[i])+" exited after "+n(p.seen)+" total tables.").join(" ");
    const rows=[];
    for(const k of Object.keys(counts)){
      for(const [index,t] of tasks.entries()){
        const i=rows.length;
        const values=pair.flatMap(q=>[nf(q.exit[i],5),sign(q.exit[i]-q.entry[i],5)]);
        rows.push([n(k),t,counts[k][index],...values,sign(pair[1].exit[i]-pair[0].exit[i],5)]);
      }
    }
    table("by-height",["Rows","Task","Problems","Control","Gain","Rising","Gain","Rising − control"],rows);
  }
  $("probe-stage").onchange=draw;
  draw();
}
