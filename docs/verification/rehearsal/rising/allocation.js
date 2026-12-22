"use strict";
function showAllocation({$,D,arms,name,n,nf,money,table}){
  const pct=i=>nf(i/10,1)+"%";
  $("size-choice").hidden=!D.larger_coverage;
  function draw(){
    const source=D[$("long-model").value];
    const i=+$("long-share").value;
    const available=+$("budget").value*(100-Number($("spare").value))/100;
    const [a,b,c]=source.control[i-1].counts;
    $("long-share").setAttribute("aria-valuetext",pct(i));
    $("long-readout").textContent=pct(i);
    $("long-counts").textContent="A gets "+n(a)+" tables, B gets "+n(b)+" and C gets "+n(c)+
      ". The spending limit after the reserve is "+money(available)+".";
    table("long-prices",["Pace",">4,096 rows",">25k rows",">50k rows","Fast checks","Bill est.","Within limit?"],
      arms.map(arm=>{
        const q=source[arm][i-1],cost=q.posted_estimate;
        return [name(arm),n(q.over_4096),n(q.over_25000),n(q.over_50000),n(q.checks),money(cost),
          cost===null?"Pending":cost<=available?"Yes":"No"];
      }));
    table("long-limits",["Pace","B + C","B tables","C tables",">4,096 rows",">25k rows",">50k rows","Bill est."],
      arms.map(arm=>{
        const grid=source[arm];
        const idx=grid.findLastIndex(q=>q.posted_estimate!==null&&q.posted_estimate<=available);
        if(idx<0)return [name(arm),grid[0].posted_estimate===null?"Pending":"None","—","—","—","—","—","—"];
        const q=grid[idx];
        return [name(arm),pct(idx+1),n(q.counts[1]),n(q.counts[2]),n(q.over_4096),n(q.over_25000),n(q.over_50000),money(q.posted_estimate)];
      }));
  }
  $("long-share").addEventListener("input",draw);
  for(const id of ["budget","spare","long-model"])$(id).addEventListener("change",draw);
  draw();
}
