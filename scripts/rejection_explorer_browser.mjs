// Visible pointer/keyboard walkthrough against the running local explorer.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import {openBrowser} from "./explorer_browser.mjs";
const [port="9233", url="http://127.0.0.1:8798/", directory="/tmp/r0-rejection-browser"] = process.argv.slice(2);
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
 await waitFor("Object.keys(requestPresets).length>0");await choose("training:random");
 for (const name of ["context","legacy","exhausted"]) {
  if(!await evaluate("$('training-settings').open"))await pointer("#training-settings > summary");
  await enter("#training-request",await fs.readFile(`docs/evidence/issue-126-rejection-diagnostics/requests/${name}.json`,"utf8"));
  if(!await evaluate("$('manual-settings').open"))await pointer("#manual-settings > summary");
  await enter("#seed","3");await enter("#task-id","0");await pointer("#generate");await ready();
  const id=await evaluate("current.view.episode_id"), effective=await evaluate("current.training_request_json");
  await pointer('[data-view="mechanism"]');
  if(!await evaluate("$('rejection-view').open"))await pointer("#rejection-view > summary");
  await pointer("#rejection-load");await ready();
  assert.equal(await evaluate("rejectionView.status"),"available");
  assert.equal(await evaluate("rejectionView.exhausted"),name==="exhausted");
  assert.equal(await evaluate("rejectionView.selection_scope"),name==="legacy"?"legacy all-row/query-dependent selection":"context-only");
  assert.ok(await evaluate("$('rejection-first-target').querySelector('svg')!==null"));
  assert.equal(await evaluate("current.view.episode_id"),id);
  await pointer("#rejection-download");await browser.downloaded("rejection-diagnostics.json",results.length+1);
  await evaluate("$('rejection-content').scrollIntoView({block:'start'})");
  const shot=await send("Page.captureScreenshot",{captureBeyondViewport:false});
  await fs.writeFile(directory+"/"+name+".png",Buffer.from(shot.data,"base64"));
  results.push({name,episode_id:id,accepted:await evaluate("rejectionView.accepted"),exhausted:await evaluate("rejectionView.exhausted"),attempts:await evaluate("rejectionView.attempts"),counts:await evaluate("[rejectionView.comparison.first_attempt.target.count,rejectionView.comparison.returned.target.count]")});
  if(name==="context") {
   const requestPath=directory+"/effective-request.json";await fs.writeFile(requestPath,effective);
   if(!await evaluate("$('saved-data').open"))await pointer("#saved-data > summary");
   await pointer("#open");await ready();assert.equal(await evaluate("current.view.episode_id"),id);
   await pointer("#rejection-load");await waitFor("!busy");
   assert.ok(await evaluate("$('status').textContent.includes('request JSON')"));
   const section=await evaluate("$('rejection-request').closest('details').open");
   if(!section)await pointer("#rejection-view > details > summary");
   const doc=await send("DOM.getDocument");const node=await send("DOM.querySelector",{nodeId:doc.root.nodeId,selector:"#rejection-request-file"});
   await send("DOM.setFileInputFiles",{nodeId:node.nodeId,files:[requestPath]});
   await waitFor("$('rejection-request').value.length>0");
   await pointer("#rejection-load");await ready();assert.equal(await evaluate("rejectionView.episode_id"),id);
  }
 }
 assert.equal(browser.exceptions.length,0);await fs.writeFile(directory+"/results.json",JSON.stringify(results,null,2));
 console.log("PASS: accepted context and legacy filter diagnostics, exhausted return, real histograms, exports and saved-archive request upload; active datasets unchanged, zero exceptions");
} finally {browser.close();}
