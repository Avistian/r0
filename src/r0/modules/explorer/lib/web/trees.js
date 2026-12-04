"use strict";
let treeWorkbench = null;
function resetTreeWorkbench() {
  treeWorkbench = null;
  $("tree-content").hidden = true;
  $("tree-notice").textContent = "Inspect retained trees for this dataset.";
  $("tree-diagram").replaceChildren();
  $("tree-node-details").textContent = "";
}
function drawTreeWorkbench() {
  const tree = treeWorkbench?.trees[number("tree-choice")];
  if (!tree) return;
  const chosen = Number($("tree-row-choice").value), path = new Set(tree.paths.find(item=>item.row===chosen)?.nodes || []);
  const flow = tree.flows?.find(item=>item.row===chosen), soft = tree.semantics.kind === "soft", strict = tree.semantics.kind === "xgboost vector";
  const compact = tree.nodes.length > 127 && !$("tree-full-topology").checked;
  const collapsed = index => compact && !path.has(index) && tree.nodes[index].left !== -1;
  const positions = new Map(); let leaves = 0, depthMax = 0;
  function place(index, depth) {
    const node=tree.nodes[index]; depthMax=Math.max(depthMax,depth);
    const x=node.left===-1 || collapsed(index) ? 80+leaves++*150 : (place(node.left,depth+1)+place(node.right,depth+1))/2;
    positions.set(index,{x,y:45+depth*105});return x;
  }
  place(0,0);
  const width=Math.max(640,leaves*150+30), height=130+depthMax*105;
  const svg=element("svg",{viewBox:`0 0 ${width} ${height}`,role:"img","aria-label":tree.name});
  svg.style.width=`${width}px`;svg.style.maxWidth="none";svg.style.height=`${height}px`;
  svg.append(element("title",{},tree.name),element("rect",{width,height,fill:"white"}));
  tree.nodes.forEach((node,index)=>{
    const a=positions.get(index);
    if(!a || collapsed(index))return;
    for (const [child,label] of [[node.left,soft?"1 − p":strict?"<":"≤"],[node.right,soft?"p":strict?"≥":">"]]) {
      if(child===-1)continue;
      const b=positions.get(child), highlighted=soft ? (flow?.masses[child] || 0)>0 : path.has(index)&&path.has(child);
      svg.append(element("path",{d:`M${a.x} ${a.y+24} L${b.x} ${b.y-22}`,fill:"none",stroke:highlighted?"#17826b":"#a0adb7","stroke-width":soft&&flow?1+5*flow.masses[child]:highlighted?3:1}));
      svg.append(element("text",{x:(a.x+b.x)/2,y:(a.y+b.y)/2,"font-size":12,fill:"#637482"},soft&&flow?`${format(flow.masses[child])}`:label));
    }
  });
  tree.nodes.forEach((node,index)=>{
    const pos=positions.get(index), leaf=node.left===-1;
    if(!pos)return;
    const group=element("g",{tabindex:0,role:"button","aria-label":`Inspect ${leaf?"leaf":"split"} ${index}`,style:"cursor:pointer"});
    group.append(element("rect",{x:pos.x-66,y:pos.y-24,width:132,height:58,rx:7,fill:path.has(index)?"#d9eee7":leaf&&node.occupancy===0?"#fff2e4":"#f1f4f6",stroke:path.has(index)||soft&&flow?.masses[index]>0?"#17826b":"#a0adb7"}));
    const title=collapsed(index)?`Collapsed subtree ${index}`:leaf?`Leaf ${node.leaf_code ?? index}`:soft?`w · x gate / τ ${format(node.temperature)}`:`input[${node.feature}] ${strict?"<":"≤"} ${format(node.threshold)}`;
    group.append(element("text",{x:pos.x,y:pos.y-3,"text-anchor":"middle","font-size":12,fill:"#243344"},title));
    group.append(element("text",{x:pos.x,y:pos.y+17,"text-anchor":"middle","font-size":11,fill:"#637482"},node.occupancy===null?"Occupancy unavailable":`${format(node.occupancy)} ${soft?"mass":"rows"}`));
    group.append(element("title",{},pretty(node)));
    group.onclick=()=>{$("tree-node-details").textContent=pretty({...node,tree:tree.name,population_scope:tree.occupancy_scope,selected_row_mass:flow?.masses[index],selected_right_probability:flow?.right_probabilities[index]});};
    group.onkeydown=event=>{if(["Enter"," "].includes(event.key)){event.preventDefault();group.onclick();}};
    svg.append(group);
  });
  $("tree-diagram").replaceChildren(svg);$("tree-diagram").scrollLeft=Math.max(0,positions.get(0).x-$("tree-diagram").clientWidth/2);$("tree-diagram").scrollTop=0;chartExports("tree-diagram",svg,"frozen-tree",tree.name);
  $("tree-scope").textContent=`${tree.occupancy_scope}${tree.population_rows===null?"":` · ${tree.population_rows} eligible original rows`}. ${tree.nodes[0]?.comparison || ""}${compact?" Diagram shows the selected-row path; off-path subtrees are explicitly collapsed. Full nodes remain in JSON.":""}`;
  $("tree-semantics").textContent=pretty({...tree.semantics,selected_row_flow:flow});
  $("tree-node-details").textContent=pretty(tree.nodes[path.size?[...path].at(-1):0]);
}
$("tree-load").onclick=()=>act("Validating frozen trees and original-row paths…",async()=>{
  const indices=$("tree-rows").value.split(",").map(value=>Number(value.trim()));
  const result=await request("tree_workbench",{indices,...explorationLimits()});
  treeWorkbench=result.tree_workbench;
  const selection=treeWorkbench.diagram_selection;
  $("tree-notice").textContent=treeWorkbench.notice+(selection?` Showing ${selection.shown_trees} of ${selection.total_retained_trees} retained trees. ${selection.truncated?"Subset: trees owned by requested original rows; change row indices to inspect other owners.":"All retained trees shown."}`:"");
  $("tree-content").hidden=!treeWorkbench.trees.length;
  $("tree-choice").replaceChildren(...treeWorkbench.trees.map((tree,i)=>new Option(tree.name,i)));
  $("tree-row-choice").replaceChildren(...treeWorkbench.original_rows.map(row=>new Option(`Original row ${row}`,row)));
  $("tree-task-values").textContent=pretty({episode_id:treeWorkbench.episode_id,source_task_id:treeWorkbench.source_task_id,original_rows:treeWorkbench.original_rows,targets:treeWorkbench.targets,scores:treeWorkbench.scores,probabilities:treeWorkbench.probabilities,clean_source:treeWorkbench.clean_source,diagram_selection:treeWorkbench.diagram_selection,source_row_mapping:treeWorkbench.source_row_mapping});
  drawTreeWorkbench();
});
$("tree-choice").onchange=drawTreeWorkbench;
$("tree-full-topology").onchange=drawTreeWorkbench;
$("tree-row-choice").onchange=drawTreeWorkbench;
$("tree-json").onclick=()=>download("tree-inspection.json",new Blob([pretty(treeWorkbench)],{type:"application/json"}));
$("tree-print").onclick=()=>{const panel=$("tree-workbench");panel.classList.add("printing");try{window.print();}finally{panel.classList.remove("printing");}};
