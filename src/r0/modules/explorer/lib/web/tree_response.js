"use strict";
let treeResponse = null;
function resetTreeResponse() {
  treeResponse = null;
  $("tree-response-component").replaceChildren();
  for (const id of ["tree-response-chart","tree-response-values","tree-response-record"]) $(id).replaceChildren();
}
function treeResponsePayload() {return {row:number("tree-response-row"),...explorationLimits()};}
$("tree-response-list").onclick=()=>act("Validating retained component bindings…",async()=>{
 const result=await request("tree_response",treeResponsePayload()); treeResponse=result.tree_response;
 $("tree-response-component").replaceChildren(...treeResponse.components.map(component=>new Option(component.name,component.name)));
 $("tree-response-notice").textContent=treeResponse.notice+" "+(treeResponse.unavailable||"");
 $("tree-response-record").textContent=pretty(treeResponse);
});
$("tree-response-run").onclick=()=>act("Evaluating exact component grid and boundary probes…",async()=>{
 const result=await request("tree_response",{...treeResponsePayload(),component:$("tree-response-component").value,axes:JSON.parse($("tree-response-axes").value),points:number("tree-response-points")});
 treeResponse=result.tree_response;
 $("tree-response-notice").textContent=treeResponse.notice+" Every marker is an exact evaluation; color shows output channel zero only. All channels and fitted class scores are retained in JSON.";
 $("tree-response-record").textContent=pretty(treeResponse);
 table("tree-response-values",["Component coordinates","Exact outputs"],treeResponse.grid.map((point,i)=>[JSON.stringify(point),JSON.stringify(treeResponse.outputs[i])]));
 const svg=element("svg",{viewBox:"0 0 640 300",role:"img","aria-label":"Exact component response samples, without interpolation"});
 const x=treeResponse.grid.map(point=>point[0]), output=treeResponse.outputs.map(value=>Array.isArray(value)?value[0]:value);
 const y=treeResponse.grid.map((point,i)=>point.length===2?point[1]:output[i]);
 const lo=Math.min(...output),hi=Math.max(...output);
 for(let i=0;i<x.length;i++){
  const circle=element("circle",{cx:30+position(x[i],Math.min(...x),Math.max(...x))*580,cy:270-position(y[i],Math.min(...y),Math.max(...y))*240,r:4,fill:`hsl(${240-position(output[i],lo,hi)*240} 65% 45%)`});
  circle.append(element("title",{},JSON.stringify({input:treeResponse.grid[i],output:treeResponse.outputs[i]})));svg.append(circle);
 }
 svg.append(element("text",{x:30,y:295},`component input[${treeResponse.axes[0].index}]; ${treeResponse.axes.length===2?"vertical: component input["+treeResponse.axes[1].index+"]":"vertical: output[0]"}`));
 $("tree-response-chart").replaceChildren(svg);
});
$("tree-response-download").onclick=()=>{if(treeResponse)download("tree-component-response.json",new Blob([pretty(treeResponse)],{type:"application/json"}));};
