// Actual pointer/keyboard walkthrough of retained row-population causal policy chains.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import path from "node:path";
import {openBrowser} from "./explorer_browser.mjs";
const [port="9253",url="http://127.0.0.1:8798/",directory="/tmp/r0-trace-ancestry-browser"] = process.argv.slice(2);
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
 await choose("#family","Linear"); await action("#generate");
 const identity=await evaluate("current.view.episode_id");
 await action('[data-view="mechanism"]'); await action("#graph");
 assert.equal(await evaluate("graphNode.id"),"target");
 await choose("#graph-connections","ancestors");
 const active=await evaluate(`Array.from(document.querySelectorAll('#generation-graph [data-node]')).filter(n=>n.getAttribute('opacity')==='1').map(n=>n.getAttribute('data-node')).sort()`);
 assert.deepEqual(active,["inputs","noise","raw","signal","target","weights"]);
 assert.equal(await evaluate(`document.querySelector('#generation-graph [data-to="split"]').getAttribute('opacity')`),"0.35");
 assert.match(await evaluate("document.getElementById('graph-connections-note').textContent"),/^5 upstream generation steps/);
 await screenshot("upstream.png");
 await pointer('#generation-graph [data-node="inputs"]');
 assert.match(await evaluate("document.getElementById('graph-connections-note').textContent"),/^0 upstream generation steps/);
 await pointer('#generation-graph [data-node="target"]');
 await choose("#graph-connections","neighbors");
 assert.equal(await evaluate(`document.querySelector('#generation-graph [data-from="raw"][data-to="signal"]').getAttribute('opacity')`),"0.35");
 assert.equal(await evaluate(`document.querySelector('#generation-graph [data-from="signal"][data-to="target"]').getAttribute('opacity')`),"1");
 assert.equal(await evaluate("current.view.episode_id"),identity);
 await choose("#graph-connections","ancestors");
 await action("#generate");
 assert.equal(await evaluate("document.getElementById('graph-connections').value"),"neighbors");
 assert.equal(await evaluate("document.getElementById('graph-connections-note').textContent"),"");
 assert.equal(browser.exceptions.length,0);
 Object.assign(result,{status:"PASS",target_upstream:active,unrelated_split_faded:true,source_has_no_ancestors:true,immediate_connections_restored:true,identity_preserved:true,regeneration_resets_view:true,browser_exceptions:0});
 console.log(JSON.stringify(result));
} catch(error){result.status="FAIL";result.error=String(error);await screenshot("failure.png");throw error;}
finally {await fs.writeFile(path.join(directory,"results.json"),JSON.stringify(result,null,2));browser.close();}
