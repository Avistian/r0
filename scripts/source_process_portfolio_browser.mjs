// Visible picker/generation/trace/replay for distinct source and process lifecycles.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import path from "node:path";
import {openBrowser} from "./explorer_browser.mjs";
const [port="9247",url="http://127.0.0.1:8801/",directory="/tmp/r0-chain-ui-browser-evidence"] = process.argv.slice(2);
const browser=await openBrowser(port,url,directory);
const {evaluate,send,waitFor,screenshot}=browser;
async function pointer(selector) {
  const point=await evaluate(`(() => {const e=document.querySelector(${JSON.stringify(selector)});e.scrollIntoView({block:'center'});const r=e.getBoundingClientRect();return {x:r.x+r.width/2,y:r.y+r.height/2,visible:e.checkVisibility()};})()`);
  assert.ok(point.visible,selector);
  for(const type of ["mousePressed","mouseReleased"])await send("Input.dispatchMouseEvent",{type,x:point.x,y:point.y,button:"left",clickCount:1});
}
async function key(key,code=key){for(const type of ["keyDown","keyUp"])await send("Input.dispatchKeyEvent",{type,key,code});}
async function enter(selector,text) {
  await pointer(selector);
  for(const type of ["keyDown","keyUp"])await send("Input.dispatchKeyEvent",{type,key:"a",code:"KeyA",windowsVirtualKeyCode:65,modifiers:2});
  await send("Input.insertText",{text});await key("Tab");
}
async function choose(selector,value) {
  const index=await evaluate(`Array.from(document.querySelector(${JSON.stringify(selector)}).options).findIndex(o=>o.value===${JSON.stringify(value)})`);
  assert.ok(index>=0,selector+" "+value);
  await pointer(selector);await key("Home");for(let i=0;i<index;i++)await key("ArrowDown");await key("Enter");await key("Tab");await waitFor("!busy");
  assert.equal(await evaluate(`document.querySelector(${JSON.stringify(selector)}).value`),value);
}
async function action(selector) {
  await pointer(selector);await waitFor("!busy",120000);
  assert.equal(await evaluate("document.getElementById('status').className"),"",await evaluate("document.getElementById('status').textContent"));
}
const results={status:"RUNNING",source:process.env.R0_EXPLORER_SOURCE || "NOT_RECORDED",cases:[],url};
const cases=[
  ["Source root: heterogeneous / gated / independent standardize (r0)","source"],
  ["Prototype root: dense / multinomial-trial-temperature-r0 / ceil-r0","prototype"],
  ["Noisy network: gated","noise"],
  ["GP columns: neural / multiclass / per-column RBF","gp-columns"],
];
try {
 await waitFor("Object.keys(constructionExamples).length>0");
 for (const [preset,kind] of cases) {
  await choose("#family","construction:"+preset);
  if(kind==="source" || kind==="prototype") {
   if(!await evaluate("$('construction-panel').open"))await pointer("#construction-panel > summary");
   if(kind==="source") {await enter("#source-root-rows","32");await action("#source-root-apply");}
   else {await choose("#prototype-lifecycle","prototype-batch-reference-v1");await action("#prototype-apply");}
  }
  await action("#generate");
  const raw=await evaluate("current.recipe_json"),recipe=JSON.parse(raw).recipe;
  if(kind==="source") {assert.equal(recipe.root.version,"sampled-source-root-base-v1");assert.equal(recipe.root.calibration_rows,32);}
  if(kind==="prototype")assert.equal(recipe.version,"prototype-batch-network-realized-v1");
  if(kind==="noise")assert.equal(recipe.version,"standalone-network-innovations-v1");
  if(kind==="gp-columns")assert.ok(recipe.version.startsWith("gp-column-"));
  await pointer('[data-view="mechanism"]');await action("#graph");
  const graph=await evaluate("generationGraph");
  assert.ok(graph.nodes.length>0);assert.deepEqual(graph.rows,[0,3]);
  await screenshot(kind+"-generation-graph.png");
  if(kind!=="gp-columns") {
   await pointer('[data-view="compare"]');await action("#mechanism-load");
   assert.ok(await evaluate("$('network-structure').querySelectorAll('svg').length>0"));
   await screenshot(kind+"-network.png");
  } else assert.equal(await evaluate("$('mechanism-load').disabled"),true);
  await pointer('[data-view="data"]');await action("#export");
  if(!await evaluate("$('saved-data').open"))await pointer("#saved-data > summary");
  await action("#open");assert.equal(await evaluate("current.recipe_json"),raw);
  await action("#replay");assert.equal(await evaluate("current.recipe_json"),raw);
  if(kind==="source" || kind==="prototype") {
   await action("#next");
   const next=JSON.parse(await evaluate("current.recipe_json")).recipe;
   if(kind==="source")assert.deepEqual(next.root,recipe.root);
   else assert.notDeepEqual(next.population,recipe.population);
   await enter("#replay-record",raw);await action("#replay");
   assert.equal(await evaluate("current.recipe_json"),raw);
  }
  results.cases.push({preset,kind,status:"PASS",recipeVersion:recipe.version,graphNodes:graph.nodes.length,
   exactOpenReplay:true,pointerKeyboard:true,graphRows:graph.rows});
  await fs.writeFile(path.join(directory,"results.json"),JSON.stringify(results,null,2));
 }
 assert.equal(browser.exceptions.length,0);results.status="PASS";
} catch(error){results.status="FAIL";results.error=String(error);throw error;}
finally{results.exceptions=browser.exceptions;await fs.writeFile(path.join(directory,"results.json"),JSON.stringify(results,null,2));browser.close();}
