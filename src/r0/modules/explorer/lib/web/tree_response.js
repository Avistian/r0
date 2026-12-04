"use strict";
let treeResponse = null;
function resetTreeResponse() {
  treeResponse = null;
  $("tree-response-component").replaceChildren();
  for (const id of ["tree-response-chart","tree-response-values","tree-response-record"]) $(id).replaceChildren();
}
$("tree-response-two-axes").onchange=()=>{$("tree-response-y-controls").hidden=!$("tree-response-two-axes").checked;};
function treeResponseAxes() {
 const override=$("tree-response-axes").value.trim();
 if(override)return JSON.parse(override);
 return ($("tree-response-two-axes").checked?["x","y"]:["x"]).map(axis=>({index:number("tree-response-"+axis+"-index"),low:number("tree-response-"+axis+"-low"),high:number("tree-response-"+axis+"-high")}));
}
function treeResponsePayload() {return {row:number("tree-response-row"),...explorationLimits()};}
$("tree-response-list").onclick=()=>act("Validating retained component bindings…",async()=>{
 const result=await request("tree_response",treeResponsePayload()); treeResponse=result.tree_response;
 $("tree-response-component").replaceChildren(...treeResponse.components.map(component=>new Option(component.name,component.name)));
 $("tree-response-notice").textContent=treeResponse.notice+" "+(treeResponse.unavailable||"");
 $("tree-response-record").textContent=pretty(treeResponse);
});
$("tree-response-run").onclick=()=>act("Evaluating exact component grid and boundary probes…",async()=>{
 const result=await request("tree_response",{...treeResponsePayload(),component:$("tree-response-component").value,axes:treeResponseAxes(),points:number("tree-response-points")});
 treeResponse=result.tree_response;
 $("tree-response-notice").textContent=treeResponse.notice+" Every marker is an exact evaluation; color shows output channel zero only. All channels and fitted class scores are retained in JSON.";
 $("tree-response-record").textContent=pretty(treeResponse);
 table("tree-response-values",["Component coordinates","Exact outputs"],treeResponse.grid.map((point,i)=>[JSON.stringify(point),JSON.stringify(treeResponse.outputs[i])]));
 const two=treeResponse.axes.length===2;
 const svg=element("svg",{viewBox:"0 0 720 340",role:"img","aria-label":"Exact component response samples, without interpolation",style:"display:block;width:100%;height:auto;max-height:360px;max-width:900px"});
 const x=treeResponse.grid.map(point=>point[0]), output=treeResponse.outputs.map(value=>Array.isArray(value)?value[0]:value);
 const y=treeResponse.grid.map((point,i)=>two?point[1]:output[i]);
 const xmin=Math.min(...x),xmax=Math.max(...x),ymin=Math.min(...y),ymax=Math.max(...y),lo=Math.min(...output),hi=Math.max(...output);
 const px=value=>70+position(value,xmin,xmax)*500,py=value=>275-position(value,ymin,ymax)*235;
 function label(x,y,text,anchor="middle"){svg.append(element("text",{x,y,"font-size":11,"text-anchor":anchor,fill:"#334155"},text));}
 for(let tick=0;tick<=4;tick++){
  const xv=xmin+(xmax-xmin)*tick/4,yv=ymin+(ymax-ymin)*tick/4;
  svg.append(element("line",{x1:px(xv),x2:px(xv),y1:40,y2:275,stroke:"#e2e8f0"}));
  label(px(xv),292,format(xv));
  if(ymin!==ymax||tick===2){svg.append(element("line",{x1:70,x2:570,y1:py(yv),y2:py(yv),stroke:"#e2e8f0"}));label(60,py(yv)+4,format(yv),"end");}
 }
 label(320,320,`Component input[${treeResponse.axes[0].index}]`);
 label(70,20,two?`Vertical: component input[${treeResponse.axes[1].index}]`:"Vertical: output[0]","start");
 for(let i=0;i<x.length;i++){
  const circle=element("circle",{cx:px(x[i]),cy:py(y[i]),r:3.5,fill:`hsl(${240-position(output[i],lo,hi)*240} 65% 45%)`});
  circle.append(element("title",{},JSON.stringify({input:treeResponse.grid[i],output:treeResponse.outputs[i]})));svg.append(circle);
 }
 if(two){
  label(640,28,"Output[0]");
  for(let i=0;i<32;i++)svg.append(element("rect",{x:610,y:40+i*235/32,width:18,height:235/32+0.5,fill:`hsl(${lo===hi?120:i/31*240} 65% 45%)`}));
  label(638,44,format(hi),"start");label(638,160,format((lo+hi)/2),"start");label(638,278,format(lo),"start");
 }
 $("tree-response-chart").replaceChildren(svg);
});
$("tree-response-download").onclick=()=>{if(treeResponse)download("tree-component-response.json",new Blob([pretty(treeResponse)],{type:"application/json"}));};
