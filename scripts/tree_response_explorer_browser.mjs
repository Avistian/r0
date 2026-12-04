// Visible pointer/keyboard walkthrough against the running local explorer.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import {openBrowser} from "./explorer_browser.mjs";
const [port="9233", url="http://127.0.0.1:8798/", directory="/tmp/r0-tree-response-browser-evidence"] = process.argv.slice(2);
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
async function ready() {await waitFor("!busy");assert.equal(await evaluate("$('status').className"),"",await evaluate("$('status').textContent"));}
try {
 await waitFor("Object.keys(requestPresets).length>0");
 for(const name of ["direct-forest-cpu","probability-forest-cpu","forest-resampling-cpu","sampled-tree-ensemble-cpu"]) {
  await choose("request:"+name);await pointer("#generate");await ready();
  const id=await evaluate("current.view.episode_id");
  await pointer('[data-view="mechanism"]');
  if(!await evaluate("$('tree-response').open"))await pointer("#tree-response > summary");
  await pointer("#tree-response-list");await ready();
  assert.ok(await evaluate("treeResponse.components.length>0"),name);
  const index=await evaluate("Math.max(0,treeResponse.components.findIndex(c=>c.kind==='soft component output'))");
  await pointer("#tree-response-component");await key("Home");for(let i=0;i<index;i++)await key("ArrowDown");await key("Enter");await key("Tab");
  await enter("#tree-response-points","3");
  const soft=await evaluate("treeResponse.components["+index+"].kind==='soft component output'");
  if(await evaluate("$('tree-response-two-axes').checked")!==soft)await pointer("#tree-response-two-axes");
  await enter("#tree-response-x-index","0");await enter("#tree-response-x-low","-1");await enter("#tree-response-x-high","1");
  if(soft){await enter("#tree-response-y-index","1");await enter("#tree-response-y-low","-1");await enter("#tree-response-y-high","1");}
  await pointer("#tree-response-run");await ready();
  assert.equal(await evaluate("current.view.episode_id"),id);
  assert.ok(await evaluate("treeResponse.grid.length>0 && treeResponse.grid.length<=289"));
  assert.equal(await evaluate("$('tree-response-chart').querySelectorAll('circle').length"),await evaluate("treeResponse.grid.length"));
  assert.ok(await evaluate("$('tree-response-chart').querySelector('svg').getBoundingClientRect().height<=360"));
  assert.ok(await evaluate("$('tree-response-chart').querySelectorAll('text').length>=8"));
  if(soft)assert.equal(await evaluate("$('tree-response-chart').querySelectorAll('rect').length"),32);
  if(name==='probability-forest-cpu')assert.ok(await evaluate("treeResponse.kind==='probabilities' && treeResponse.semantics.emission==='not resampled'"));
  if(name==='forest-resampling-cpu')assert.ok(await evaluate("treeResponse.fitted_output_scores!==null"));
  await pointer("#tree-response-download");await browser.downloaded("tree-component-response.json",results.length+1);
  await evaluate("$('tree-response').scrollIntoView({block:'start'})");
  const shot=await send("Page.captureScreenshot",{captureBeyondViewport:false});await fs.writeFile(directory+"/"+name+".png",Buffer.from(shot.data,"base64"));
  await evaluate("$('tree-response-chart').scrollIntoView({block:'center'})");
  const chartShot=await send("Page.captureScreenshot",{captureBeyondViewport:false});await fs.writeFile(directory+"/"+name+"-chart.png",Buffer.from(chartShot.data,"base64"));
  results.push({name,episode_id:id,component:await evaluate("treeResponse.component"),points:await evaluate("treeResponse.grid.length"),boundaries:await evaluate("treeResponse.boundaries.length"),soft});
 }
 assert.equal(browser.exceptions.length,0);
 await fs.writeFile(directory+"/results.json",JSON.stringify(results,null,2));
 console.log("PASS: direct, probability, fitted and retained soft response samples, unchanged active episodes, exact JSON download and zero browser exceptions");
} finally {browser.close();}
