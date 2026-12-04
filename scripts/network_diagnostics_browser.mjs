// Actual pointer/keyboard walkthrough of retained row-population causal policy chains.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import path from "node:path";
import {openBrowser} from "./explorer_browser.mjs";
const [port="9253",url="http://127.0.0.1:8798/",directory="/tmp/r0-network-diagnostics-browser"] = process.argv.slice(2);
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

const result={status:"RUNNING"};
try {
 await waitFor("Object.keys(constructionExamples).length>0");
 await pointer("#saved-data > summary");
 await enter("#replay-record",await fs.readFile("docs/evidence/issue-126-network-diagnostics/example-record.json","utf8"));
 await action("#replay");
 const original=await evaluate("({id:current.view.episode_id,record:current.recipe_json})");
 await action('[data-view="mechanism"]');
 await enter("#graph-rows","9,2,9");await action("#graph");
 await choose("#graph-connections","activation");
 await pointer('#generation-graph [data-node="network-block-1-expert-0-activation"]');
 const note=await evaluate("document.getElementById('graph-connections-note').textContent");
 assert.match(note,/2 flagged of 2/);assert.match(note,/inactive_relu/);assert.match(note,/selected original rows only/);
 assert.equal(await evaluate(`document.querySelector('#generation-graph [data-node="network-block-2-expert-0-activation"]').getAttribute('opacity')`),"1");
 assert.equal(await evaluate(`document.querySelector('#generation-graph [data-node="network-block-1-expert-0-affine"]').getAttribute('opacity')`),".3");
 assert.deepEqual(await evaluate("graphNode.parameters.inspection_diagnostics.activation.boundary_fraction"),[1,1,0]);
 await screenshot("activation-overlay.png");
 await pointer('#generation-graph [data-node="network-block-2-expert-0-activation"]');
 assert.match(await evaluate("document.getElementById('graph-connections-note').textContent"),/saturated_activation/);
 assert.deepEqual(await evaluate("graphNode.parameters.inspection_diagnostics.activation.boundary_fraction"),[1]);
 await choose("#graph-connections","neighbors");
 assert.equal(await evaluate(`document.querySelector('#generation-graph [data-node="network-block-1-expert-0-affine"]').getAttribute('opacity')`),"1");
 assert.equal(await evaluate("current.view.episode_id"),original.id);assert.equal(await evaluate("current.recipe_json"),original.record);
 await choose("#family","Linear"); await action("#generate");
 assert.equal(await evaluate("document.getElementById('graph-connections').value"),"neighbors");
 assert.equal(browser.exceptions.length,0);
 Object.assign(result,{status:"PASS",selected_rows:[9,2,9],inactive_relu:[1,1,0],saturated_tanh:[1],flagged_steps:2,identity_preserved:true,ordinary_view_restored:true,family_switch_restored:true,browser_exceptions:0});
 console.log(JSON.stringify(result));
} catch(error){result.status="FAIL";result.error=String(error);await screenshot("failure.png");throw error;}
finally {await fs.writeFile(path.join(directory,"results.json"),JSON.stringify(result,null,2));browser.close();}
