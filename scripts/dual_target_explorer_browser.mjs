// Visible pointer/keyboard walkthrough against the running local explorer.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import {openBrowser} from "./explorer_browser.mjs";
const [port="9231", url="http://127.0.0.1:8776/", directory="/tmp/r0-explorer126-workbench-evidence"] = process.argv.slice(2);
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
async function ready() { await waitFor("!busy"); assert.equal(await evaluate("document.getElementById('status').className"),"",await evaluate("document.getElementById('status').textContent")); }
try {
  await waitFor("Object.keys(requestPresets).length > 0");
  await choose("Linear"); await pointer("#generate"); await ready();
  const identity=await evaluate("current.view.episode_id");
  const threshold=await evaluate("current.view.rows.find(row=>row.index===0).target");
  await pointer('[data-view="mechanism"]');
  await enter("#dual-target-boundaries",JSON.stringify([threshold]));
  await pointer("#dual-target-load"); await ready();
  assert.equal(await evaluate("dualTargetView.class_indices[0]"),1);
  assert.equal(await evaluate("dualTargetView.regression_values[0]"),threshold);
  assert.equal(await evaluate("current.view.episode_id"),identity);
  await screenshot("dual-target-equality.png");
  await pointer("#dual-target-export"); await ready(); await browser.downloaded("dual-target-pair.zip");
  assert.equal(await evaluate("current.view.episode_id"),identity);
  await pointer("#dual-target-json"); await browser.downloaded("dual-target-diagnostic.json");
  results.push({case:"regression equality and export",episode_id:identity,threshold,upper_class:1});
  await choose("training:random"); await pointer("#training-settings > summary");
  await enter("#training-request",await fs.readFile("configs/generation/spatial-dual-target-cpu.json","utf8"));
  await pointer("#generate"); await ready();
  assert.equal(await evaluate("current.view.family"),"dual-target-fixed-boundaries");
  const spatial=await evaluate("({id:current.view.episode_id,archive:current.archive,record:current.recipe_json,task_id:current.view.recipe.task_id})");
  await pointer('[data-view="mechanism"]'); await pointer("#dual-target-load"); await ready();
  assert.equal(await evaluate("dualTargetView.mode"),"retained mapping");
  assert.equal(await evaluate("current.view.episode_id"),spatial.id);
  await screenshot("spatial-dual-target.png");
  await pointer("#saved-data > summary");
  await enter("#archive-path",spatial.archive); await enter("#saved-id",String(spatial.task_id));
  await pointer("#open"); await ready(); assert.equal(await evaluate("current.view.episode_id"),spatial.id);
  await enter("#replay-record",spatial.record); await pointer("#replay"); await ready();
  assert.equal(await evaluate("current.view.episode_id"),spatial.id);
  results.push({case:"spatial dual saved/open/replay",episode_id:spatial.id});
  assert.equal(browser.exceptions.length,0);
  await fs.writeFile(directory+"/results.json",JSON.stringify(results,null,2));
  console.log("PASS: visible exact-cutpoint equality, paired ZIP export, unchanged active dataset, spatial dual creation/open/replay and no runtime exceptions");
} finally {browser.close();}
