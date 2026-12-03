// Actual pointer/keyboard walkthrough of actual generated observation and intervention lessons.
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
const results={status:"RUNNING",url,setup:"Public learning_flows and generate requests; replay uses visible Generate button"};
try {
  await waitFor("Object.keys(constructionExamples).length>0");
  await choose("#family","Linear");
  await evaluate(`(async()=>{const p=await request('learning_flows',{});const c=p.learning_flows.cases.affine_clip;show(await request('generate',{record_json:c.record_json,max_seconds:30}));})()`);
  const before=await evaluate("({id:current.view.episode_id,record:current.recipe_json})");
  await action("#generate");
  assert.deepEqual(await evaluate("({id:current.view.episode_id,record:current.recipe_json})"),before);
  await pointer("#manual-settings > summary");
  await enter("#seed","18");
  await pointer("#generate");await waitFor("!busy");
  assert.match(await evaluate("document.getElementById('status').textContent"),/original source and identity/);
  assert.equal(await evaluate("current.view.episode_id"),before.id);
  await screenshot("observed-replay.png");
  await choose("#family","Linear");await action("#generate");
  assert.notEqual(await evaluate("current.view.episode_id"),before.id);
  assert.equal(await evaluate("Boolean(current.view.recipe.observation)"),false);
  results.status="PASS";results.episode=before.id;results.identityEdit="refused, active episode retained";
} catch(error){results.status="FAIL";results.error=String(error);throw error;}
finally{await fs.writeFile(path.join(directory,"results.json"),JSON.stringify(results,null,2));await browser.close();}
