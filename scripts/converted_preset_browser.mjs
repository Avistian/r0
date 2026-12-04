// Actual pointer/keyboard walkthrough of retained row-population causal policy chains.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import path from "node:path";
import {openBrowser} from "./explorer_browser.mjs";
const [port="9253",url="http://127.0.0.1:8798/",directory="/tmp/r0-converted-fixed-browser"] = process.argv.slice(2);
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

const result={status:"RUNNING",cases:[]};
try {
 await waitFor("Object.keys(constructionExamples).length>0");
 await pointer("#manual-settings > summary");await enter("#seed","23");await enter("#task-id","29");
 await pointer("#construction-panel > summary");
 for(const name of ["Typed categorical converter pipelines","Typed converters + innovations (r0 extension)"]) {
  await choose("#family","construction:"+name);await enter("#construction-seed","17");
  await action("#generate");
  const original=await evaluate("({id:current.view.episode_id,record:current.recipe_json,archive:current.archive,task:current.view.recipe.task_id})");
  assert.equal(await evaluate("current.view.recipe.recipe.version"),"sampled-converted-graph-v1");
  await action('[data-view="mechanism"]');await enter("#graph-rows","9,2,9");await action("#graph");
  assert.deepEqual(await evaluate("generationGraph.rows"),[9,2,9]);
  assert.ok(await evaluate("generationGraph.nodes.length>0"));
  if(result.cases.length===0)await screenshot("converted-preset-trace.png");
  if(!await evaluate("document.getElementById('saved-data').open"))await pointer("#saved-data > summary");
  await enter("#archive-path",original.archive);await enter("#saved-id",String(original.task));await action("#open");
  assert.equal(await evaluate("current.view.episode_id"),original.id);assert.equal(await evaluate("current.recipe_json"),original.record);
  result.cases.push({name,construction_seed:17,seed:23,task_id:29,episode_id:original.id,trace_rows:[9,2,9],exact_reopen:true});
 }
 assert.equal(browser.exceptions.length,0);result.browser_exceptions=0;result.status="PASS";console.log(JSON.stringify(result));
} catch(error){result.status="FAIL";result.error=String(error);await screenshot("failure.png");throw error;}
finally {await fs.writeFile(path.join(directory,"results.json"),JSON.stringify(result,null,2));browser.close();}
