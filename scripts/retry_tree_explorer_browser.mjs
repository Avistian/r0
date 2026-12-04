// Visible pointer/keyboard walkthrough against the running local explorer.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import {openBrowser} from "./explorer_browser.mjs";
const [port="9233", url="http://127.0.0.1:8798/", directory="/tmp/r0-retry-tree-browser-evidence"] = process.argv.slice(2);
const browser = await openBrowser(port, url, directory);
const {evaluate, send, waitFor, screenshot} = browser;
async function pointer(selector) {
  const position = await evaluate(`(() => {const e=document.querySelector(${JSON.stringify(selector)}); e.scrollIntoView({block:'center'}); const r=e.getBoundingClientRect(); return {x:r.x+r.width/2,y:r.y+r.height/2,visible:e.checkVisibility()};})()`);
  assert.ok(position.visible, selector + " must be visible");
  for (const type of ["mousePressed","mouseReleased"]) await send("Input.dispatchMouseEvent", {type, x:position.x,y:position.y,button:"left",clickCount:1});
}
async function key(key,code=key) {
  for (const type of ["keyDown","keyUp"]) await send("Input.dispatchKeyEvent",{type,key,code});
}
async function enter(selector,text) {
  await pointer(selector);
  await send("Input.dispatchKeyEvent",{type:"keyDown",key:"a",code:"KeyA",windowsVirtualKeyCode:65,modifiers:2});
  await send("Input.dispatchKeyEvent",{type:"keyUp",key:"a",code:"KeyA",windowsVirtualKeyCode:65,modifiers:2});
  await send("Input.insertText",{text});
  await key("Tab"); await waitFor("!busy");
}
async function choose(value) {
  const index = await evaluate(`Array.from(document.getElementById('family').options).findIndex(o=>o.value===${JSON.stringify(value)})`);
  assert.ok(index >= 0, value);
  await pointer("#family"); await key("Home");
  for (let n=0; n<index; n++) await key("ArrowDown");
  await key("Enter"); await key("Tab"); await waitFor("!busy");
  assert.equal(await evaluate("document.getElementById('family').value"),value);
}
const results=[];
async function ready(){await waitFor("!busy");assert.equal(await evaluate("$('status').className"),"",await evaluate("$('status').textContent"));}
try{
 await waitFor("Object.keys(requestPresets).length>0");
 for(const name of ["tabicl-retried-tree-cpu","tabforest-batch-cpu"]){
  await choose("request:"+name);
  if(!await evaluate("$('manual-settings').open"))await pointer("#manual-settings > summary");
  await enter("#seed","28");await enter("#task-id","0");
  await pointer("#generate");await ready();
  if(!await evaluate("$('exploration-settings').open"))await pointer("#exploration-settings > summary");
  await enter("#exploration-limits","{}");
  const id=await evaluate("current.view.episode_id");
  await pointer('[data-view="mechanism"]');await pointer("#tree-load");await waitFor("!busy");
  const refusal=await evaluate("$('status').textContent");
  assert.match(refusal,/limits|node limit/);
  assert.equal(await evaluate("current.view.episode_id"),id);
  await enter("#exploration-limits",JSON.stringify(name.includes("retried")?{working_bytes:1073741824}:{nodes:4096}));
  await pointer("#tree-load");await ready();
  assert.ok(await evaluate("treeWorkbench.trees.length>0"));
  assert.ok(await evaluate("$('tree-notice').textContent.includes('retained trees')"));
  if(name==="tabforest-batch-cpu") {
   assert.ok(await evaluate("$('tree-scope').textContent.includes('explicitly collapsed')"));
   assert.ok(await evaluate("$('tree-diagram').querySelectorAll('g').length < treeWorkbench.trees[0].nodes.length"));
   await pointer("#tree-full-topology");
   assert.equal(await evaluate("$('tree-diagram').querySelectorAll('g').length"),await evaluate("treeWorkbench.trees[0].nodes.length"));
   await pointer("#tree-full-topology");
  }
  await evaluate("$('tree-diagram').scrollIntoView({block:'center'})");
  let shot=await send("Page.captureScreenshot",{captureBeyondViewport:false});await fs.writeFile(directory+"/"+name+"-tree.png",Buffer.from(shot.data,"base64"));
  if(!await evaluate("$('tree-response').open"))await pointer("#tree-response > summary");
  await pointer("#tree-response-list");await ready();
  assert.ok(await evaluate("treeResponse.components.length>0"));
  const split=await evaluate("treeWorkbench.trees[0].nodes[0]");
  await enter("#tree-response-x-index",String(split.feature));
  await enter("#tree-response-x-low",String(split.threshold-0.00001));
  await enter("#tree-response-x-high",String(split.threshold+0.00001));
  await enter("#tree-response-points","3");await pointer("#tree-response-run");await ready();
  assert.equal(await evaluate("current.view.episode_id"),id);
  assert.ok(await evaluate("treeResponse.outputs.length>0"));
  await pointer("#tree-response-download");await browser.downloaded("tree-component-response.json",results.length+1);
  await evaluate("$('tree-response-chart').scrollIntoView({block:'center'})");
  shot=await send("Page.captureScreenshot",{captureBeyondViewport:false});await fs.writeFile(directory+"/"+name+"-response.png",Buffer.from(shot.data,"base64"));
  results.push({name,low_cap_refusal:refusal,episode_id:id,trees:await evaluate("treeWorkbench.trees.length"),component:await evaluate("treeResponse.component"),samples:await evaluate("treeResponse.grid.length")});
 }
 await choose("request:direct-forest-cpu");
 if(!await evaluate("$('training-settings').open"))await pointer("#training-settings > summary");
 const direct=JSON.parse(await fs.readFile("configs/generation/direct-forest-cpu.json","utf8"));
 direct.recipe.rows=80;direct.recipe.context_rows=40;direct.recipe.plan.populations=80;direct.recipe.plan.max_depth=1;
 await enter("#training-request",JSON.stringify(direct));await pointer("#generate");await ready();
 const ownerId=await evaluate("current.view.episode_id");
 await pointer('[data-view="mechanism"]');await enter("#tree-rows","79,0");await pointer("#tree-load");await ready();
 assert.deepEqual(await evaluate("treeWorkbench.trees.map(t=>t.semantics.original_population)"),[79,79,0,0]);
 assert.equal(await evaluate("treeWorkbench.diagram_selection.total_retained_trees"),160);
 assert.equal(await evaluate("treeWorkbench.diagram_selection.shown_trees"),4);
 assert.ok(await evaluate("$('tree-notice').textContent.includes('Subset')"));
 await evaluate("$('tree-diagram').scrollIntoView({block:'center'})");
 const ownShot=await send("Page.captureScreenshot",{captureBeyondViewport:false});
 await fs.writeFile(directory+"/selected-original-owners.png",Buffer.from(ownShot.data,"base64"));
 if(!await evaluate("$('tree-response').open"))await pointer("#tree-response > summary");
 await enter("#tree-response-row","79");await pointer("#tree-response-list");await ready();
 assert.equal(await evaluate("treeResponse.components[0].semantics.row_population"),79);
 assert.equal(await evaluate("current.view.episode_id"),ownerId);
 results.push({name:"direct-forest-80-owners",episode_id:ownerId,total:160,shown:4,response_owner:79});
 await choose("Linear");
 assert.ok(await evaluate("$('exploration-limits').checkVisibility()"));
 assert.deepEqual(JSON.parse(await evaluate("$('exploration-limits').value")),{nodes:4096});
 assert.equal(browser.exceptions.length,0);await fs.writeFile(directory+"/results.json",JSON.stringify(results,null,2));
 console.log("PASS: actual retry and TabForest presets expose retained diagrams and exact component response exports with explicit caller caps without changing active datasets; zero exceptions");
}finally{browser.close();}
