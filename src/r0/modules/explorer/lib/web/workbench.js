"use strict";
let constructionExamples = {}, mechanismDraft = null, mechanismInfo = null;
let mechanismGeometrySnapshot = null;
function explorationLimits() {
  const caps = JSON.parse($("exploration-limits").value);
  if (!caps || Array.isArray(caps) || typeof caps !== "object") throw new Error("Exploration caps must be a JSON object.");
  return Object.keys(caps).length ? {causal_limits: caps} : {};
}
function resetWorkbench() {
  mechanismDraft = null; mechanismInfo = null; mechanismGeometrySnapshot = null;
  resetNetworkWorkbench(); resetObservationDrafts();
  $("workbench-content").hidden = true;
  $("workbench-note").textContent = "The original dataset remains active while you create a linked mechanism edit.";
  $("edit-results").hidden = !current?.edit;
  if (current?.edit) {
    const edit = current.edit;
    $("edit-path").value = edit.path;
    $("edit-semantics").textContent = edit.card.semantics;
    $("edit-card").textContent = pretty({path: edit.path, after_archive: edit.after_archive, ...edit.card});
    const rows = [current.view.rows, edit.after.rows];
    const xs = rows.flatMap(rs => rs.map(r => r.inputs[0])), ys = rows.flatMap(rs => rs.map(r => r.target));
    ["before", "after"].forEach((side, i) => {
      const {svg, x, y} = plotFrame(`edit-${side}-plot`, `${side} mechanism`, "x0", current.view.feature_schema ? "Target value / declared category index" : "Observed target", Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys));
      for (const row of rows[i]) {
        const dot = element("circle", {cx:x(row.inputs[0]), cy:y(row.target), r:3, fill: row.role === "context" ? "#17826b" : "#d78949"});
        dot.append(element("title", {}, `Row ${row.index}: x0=${row.inputs[0]}, target=${row.target_label ?? row.target}`)); svg.append(dot);
      }
    });
  }
}
function mechanismEquation(node) { return node.equation || node; }
function mechanismChannelGeometry(index) {
  if (pretty(mechanismDraft.nodes) !== mechanismGeometrySnapshot) return {status:"unvalidated-draft", note:"Generate the linked edit to validate changed channel geometry."};
  const info = mechanismInfo.nodes[index];
  let offset = 0;
  const spans = mechanismEquation(mechanismDraft.nodes[index]).parents.map(parent => {
    const source = mechanismInfo.nodes[parent], width = source.encoded_width ?? source.width;
    const span = {node:parent,start:offset,stop:offset+width,width}; offset += width; return span;
  });
  return {status:"retained-original",value_width:info.width,encoded_width:info.encoded_width ?? info.width,score_width:info.score_width ?? info.width,parent_input_width:offset,parent_input_spans:spans,note:"Half-open input spans follow declared parent order. Native categories feed encoded states, not displayed category codes. Root inputs come from their declared root law."};
}
function causalStructure() {
  const nodes = mechanismDraft.nodes, width = Math.max(540, nodes.length * 180), height = 210;
  const svg = element("svg", {viewBox:`0 0 ${width} ${height}`, role:"img", "aria-label":"Causal structure and channel assignments"});
  svg.append(element("rect", {width, height, fill:"white"}));
  const selected = Number($("mechanism-node").value), ancestors = new Set([selected]);
  for (let i = selected; i >= 0; i--) if (ancestors.has(i)) mechanismEquation(nodes[i]).parents.forEach(p => ancestors.add(p));
  nodes.forEach((node, i) => mechanismEquation(node).parents.forEach(parent => {
    const edge = element("path", {d:`M ${50+parent*180} 105 Q ${50+(parent+i)*90} ${20+10*(i-parent)} ${50+i*180} 105`, stroke:ancestors.has(i)&&ancestors.has(parent)?"#17826b":"#b4c0c8", fill:"none", "stroke-width":2});
    const span = mechanismChannelGeometry(i).parent_input_spans?.find(item => item.node === parent);
    const dimensions = span ? `${span.width} encoded → input [${span.start},${span.stop})` : "Draft geometry awaits validation";
    edge.append(element("title", {}, `Node ${parent} → node ${i}: ${dimensions}`)); svg.append(edge);
    if (i === selected) svg.append(element("text", {x:50+(parent+i)*90,y:60+5*(i-parent),"text-anchor":"middle","font-size":10,fill:"#23443b"}, dimensions));
    svg.append(element("path", {d:`M ${44+i*180} 95 L ${50+i*180} 105 L ${54+i*180} 94`, stroke:"#637482", fill:"none"}));
  }));
  nodes.forEach((node,i) => {
    const info = mechanismInfo.nodes[i], group = element("g", {tabindex:0, role:"button", "aria-label":`Inspect causal node ${i}`, style:"cursor:pointer"});
    group.append(element("rect",{x:20+i*180,y:105,width:150,height:85,rx:10,fill:i===selected?"#d9eee7":ancestors.has(i)?"#eef7f3":"#f1f4f6",stroke:"#78928a"}));
    const observed = mechanismInfo.converted ? mechanismDraft.observed.filter(r=>r.node===i).map(r=>r.capture ?? r.channel) : mechanismDraft.observed.filter(([n]) => n===i).map(([,c]) => c), targets = mechanismInfo.converted ? (mechanismDraft.target.node===i ? [mechanismDraft.target.capture ?? mechanismDraft.target.channel] : []) : (mechanismInfo.native ? [mechanismDraft.target] : mechanismDraft.target).filter(([n]) => n===i).map(([,c])=>c);
    let occupied=new Set([...observed,...targets]);
    if(mechanismInfo.converted) {
      occupied=new Set();
      for(const ref of [...mechanismDraft.observed,mechanismDraft.target].filter(r=>r.node===i)) {
        if(ref.capture!==null&&ref.capture!==undefined) {
          const converter=node.converters.find(c=>c.name===ref.capture);
          if(converter)for(let j=converter.start;j<converter.stop;j++)occupied.add(j);
        } else occupied.add(ref.channel);
      }
    }
    const hidden = info.width - occupied.size;
    for (const [j,text] of [`Node ${i} · ${info.width} ${mechanismInfo.vector ? "variables" : "channels"}`,`Observed: ${observed.join(",") || "none"}`,`Target: ${targets.join(",") || "none"} · hidden ${hidden}`].entries()) group.append(element("text",{x:30+i*180,y:126+j*22,"font-size":11,fill:"#23443b"},text));
    group.onclick = () => {$("mechanism-node").value=String(i); selectMechanismNode();};
    group.onkeydown = event => {if (["Enter"," "].includes(event.key)) {event.preventDefault();group.onclick();}};
    svg.append(group);
  });
  $("causal-structure").replaceChildren(svg);
  chartExports("causal-structure", svg, "causal-structure", "Causal structure");
}
function selectMechanismNode() {
  const index = Number($("mechanism-node").value), node = mechanismEquation(mechanismDraft.nodes[index]);
  const observationDraft=observationNodeDraft(index);
  $("mechanism-pipeline-label").hidden=!node.pipeline;
  if(node.pipeline) $("mechanism-pipeline").value=pretty(node.pipeline);
  $("mechanism-domain-label").hidden=!(mechanismInfo.native||mechanismInfo.converted);
  $("mechanism-domain-label").firstChild.textContent=mechanismInfo.converted?"Categorical converter records (JSON)":"Native variable domain (JSON)";
  $("mechanism-observed").closest("label").firstChild.textContent=mechanismInfo.converted?"Observed readout references (node + channel or capture)":"Observed [node, channel] pairs";
  $("mechanism-target").closest("label").firstChild.textContent=mechanismInfo.converted?"Target readout reference (node + channel or capture)":"Target [node, channel] (native) or pairs";
  if(mechanismInfo.converted) $("mechanism-domain").value=pretty(mechanismDraft.nodes[index].converters);
  if(mechanismInfo.native) $("mechanism-domain").value=pretty(mechanismDraft.nodes[index].domains || mechanismDraft.nodes[index].domain);
  $("mechanism-parents").value = pretty(node.parents);
  $("mechanism-noise").value = pretty(node.noise_scale);
  $("mechanism-function").value = pretty(node.function);
  $("mechanism-node-info").textContent = pretty({...mechanismInfo.nodes[index], channel_geometry:mechanismChannelGeometry(index), geometry:mechanismInfo.geometry, observation_selection:mechanismInfo.observation_selection, note:"Green highlights the selected node and its ancestors. Hidden channels are not selected as observed features or targets. Values and equations are available in the generation-process drill-down below."});
  if(observationDraft)for(const [id,value] of Object.entries(observationDraft))$(id).value=value;
  causalStructure();
}
function fillConstructionPreset() {const example=constructionExamples[$("construction-family").value]; fillInnovationControls(example); fillConverterControls(example); $("construction-controls").value=recipeJSONStringify(example); $("construction-seed").disabled=["native","network-authored"].includes(example.topology); $("sampled-native-controls-note").hidden=!["sampled-native","sampled-native-vector"].includes(example.topology); $("parent-controls-note").hidden=!example.composition; $("fitted-controls-note").hidden=!["fitted","sampled-fitted"].includes(example.topology); $("sampled-fitted-controls-note").hidden=example.topology!=="sampled-fitted"; networkConstructionNote(example); $("xgboost-controls-note").hidden=example.topology!=="xgboost-fitted"; $("population-fitted-controls-note").hidden=!["population-fitted","sampled-population-fitted"].includes(example.topology); $("sampled-population-controls-note").hidden=example.topology!=="sampled-population-fitted";}
$("construction-family").onchange = fillConstructionPreset;
$("construct").onclick = () => act("Constructing, generating and saving mechanism…", async () => show(await request("construct", {controls:JSON.parse($("construction-controls").value), construction_seed:$("construction-seed").value, seed:$("seed").value, task_id:$("task-id").value, ...limits()})));
$("mechanism-load").onclick = () => act("Verifying mechanism archive…", async () => {
  mechanismInfo = await request("mechanism", {...limits()});
  if (mechanismInfo.network) {showNetworkEditor(mechanismInfo); return;}
  resetObservationDrafts();
  mechanismDraft = mechanismInfo.editable_recipe;
  mechanismGeometrySnapshot = pretty(mechanismDraft.nodes);
  $("workbench-content").hidden = false; $("workbench-note").textContent = mechanismInfo.notice;
  $("mechanism-node").replaceChildren(...mechanismInfo.nodes.map(n=>new Option(`Node ${n.index} · ${n.function}`,n.index)));
  $("mechanism-recipe").value=pretty(mechanismDraft); $("mechanism-observed").value=pretty(mechanismDraft.observed); $("mechanism-target").value=pretty(mechanismDraft.target);
  selectMechanismNode();
});
$("mechanism-node").onchange=selectMechanismNode;
$("mechanism-apply").onclick=()=>act("Updating mechanism draft…",async()=>{
  if(mechanismInfo.observation_selection){await applyObservationDraft();return;}
  if(mechanismInfo.convolution){await applyConvolutionDraft();return;}
  const selected=mechanismDraft.nodes[Number($("mechanism-node").value)], node=mechanismEquation(selected);
  if(node.pipeline) node.pipeline=JSON.parse($("mechanism-pipeline").value);
  if(mechanismInfo.converted) selected.converters=JSON.parse($("mechanism-domain").value);
  if(mechanismInfo.native) selected[selected.domains ? "domains" : "domain"]=JSON.parse($("mechanism-domain").value);
  node.parents=JSON.parse($("mechanism-parents").value); node.noise_scale=JSON.parse($("mechanism-noise").value); node.function=JSON.parse($("mechanism-function").value);
  $("mechanism-recipe").value=pretty(mechanismDraft); $("workbench-note").textContent="Draft changed. Generate the edit to validate dimensions and save a linked comparison.";
});
$("mechanism-save").onclick=()=>act("Validating, generating and saving edit…",async()=>{
  const recipe=JSON.parse($("mechanism-recipe").value); recipe.observed=JSON.parse($("mechanism-observed").value); recipe.target=JSON.parse($("mechanism-target").value);
  show(await request("edit",{recipe,...limits()}));
});
$("edit-open").onclick=()=>act("Verifying saved mechanism edit…",async()=>show(await request("open_edit",{path:$("edit-path").value,...explorationLimits()})));
$("edit-export").onclick=()=>act("Exporting mechanism edit…",async()=>{
  const result=await request("edit_export",{max_bytes:number("bytes")*1024**2,expected_edit_id:current.edit.card.after_episode_id});
  download(result.name,new Blob([Uint8Array.from(atob(result.data),c=>c.charCodeAt(0))],{type:result.mime}));
});
request("construction_examples").then(result=>{
  constructionExamples=Object.fromEntries(Object.entries(result.examples_json).map(([key,text])=>[key,parseRecipeJSON(text)]));
  $("construction-family").replaceChildren(...Object.keys(constructionExamples).map(name=>new Option(name,name)));
  fillConstructionPreset();
  if (typeof refreshGeneratorCatalog === "function") refreshGeneratorCatalog();
}).catch(error=>{$("status").className="error";$("status").textContent=error.message;});
