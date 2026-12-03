// Visible pointer/keyboard walkthrough against the running local explorer.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import {openBrowser} from "./explorer_browser.mjs";
const [port="9233", url="http://127.0.0.1:8798/", directory="/tmp/r0-tree-portfolio-browser"] = process.argv.slice(2);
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
try {
 await waitFor("Object.keys(requestPresets).length>0");
 for (const name of ["soft-oblique-tree-cpu","sampled-tree-extension-cpu","receipt-backed-soft-tree-cpu"]) {
  await choose("request:"+name);
  const note=await evaluate("$('generator-note').textContent");
  assert.ok(note.includes(name.startsWith("receipt")?"exact receipt":"receipt"));
  await pointer("#generate");await ready();
  const id=await evaluate("current.view.episode_id");
  await pointer('[data-view="mechanism"]');await pointer("#tree-load");await ready();
  if(name.startsWith("receipt")) {
   assert.ok(await evaluate("treeWorkbench.trees.length===1 && treeWorkbench.trees[0].semantics.kind==='soft' && treeWorkbench.trees[0].flows.length>0"));
  } else {
   assert.equal(await evaluate("treeWorkbench.trees.length"),0);
   assert.ok(await evaluate("$('tree-notice').textContent.includes('no uniquely recoverable tree topology')"));
   await pointer("#graph");await ready();
   assert.ok(await evaluate("$('generation-graph').querySelector('svg')!==null"));
   await enter("#curve-points","3");await pointer("#curve");await ready();
   assert.ok(await evaluate("!$('curve-json').hidden"));
   await pointer("#curve-json");await browser.downloaded("response-curve.json",results.length+1);
  }
  if(!await evaluate("$('tree-response').open"))await pointer("#tree-response > summary");
  await pointer("#tree-response-list");await ready();
  assert.equal(await evaluate("treeResponse.components.length>0"),name.startsWith("receipt"));
  assert.equal(await evaluate("current.view.episode_id"),id);
  await evaluate("$('tree-workbench').scrollIntoView({block:'center'})");
  const shot=await send("Page.captureScreenshot",{captureBeyondViewport:false});
  await fs.writeFile(directory+"/"+name+".png",Buffer.from(shot.data,"base64"));
  results.push({name,note,episode_id:id,trees:await evaluate("treeWorkbench.trees.length"),components:await evaluate("treeResponse.components.length"),compiled_graph_and_curve:!name.startsWith("receipt")});
 }
 assert.equal(browser.exceptions.length,0);
 await fs.writeFile(directory+"/results.json",JSON.stringify(results,null,2));
 console.log("PASS: historical snapshots disclose missing source topology while compiled graph/curves work; receipt-backed soft choice exposes true source mass paths; zero exceptions");
} finally {browser.close();}
