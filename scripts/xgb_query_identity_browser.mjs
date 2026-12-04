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
try {
 await waitFor("Object.keys(constructionExamples).length>0");
 await choose("#family","construction:Population XGBoost: support-only · mixed vector root → fitted numeric descendant");
 await choose("#family","construction:Population XGBoost: independent-ancestors · mixed vector root → fitted numeric descendant");
 const adjusted=await evaluate("['seed','task-id'].map(id=>$(id).value)");
 assert.deepEqual(adjusted,["71","74"]);
 await action("#generate");
 assert.equal(await evaluate("current.view.recipe.recipe.population"),"independent-ancestors");
 assert.deepEqual(await evaluate("[current.view.recipe.recipe.fit_seed,current.view.recipe.recipe.fit_task_id]"),[71,73]);
 await screenshot("independent-query-after-support.png");
 await choose("#family","Linear");if(!await evaluate("$('manual-settings').open"))await pointer("#manual-settings > summary");await enter("#seed","89");await enter("#task-id","97");
 await choose("#family","construction:Population XGBoost: independent-ancestors · mixed vector root → fitted numeric descendant");
 const preserved=await evaluate("['seed','task-id'].map(id=>$(id).value)");
 assert.deepEqual(preserved,["89","97"]);await action("#generate");
 const frozen=await evaluate("JSON.stringify(current.view.recipe.recipe)");
 await action("#next");
 assert.equal(await evaluate("JSON.stringify(current.view.recipe.recipe)"),frozen);
 assert.equal(await evaluate("$('task-id').value"),"98");
 await choose("#family","Linear");await action("#generate");
 assert.equal(await evaluate("current.view.recipe.recipe.version"),"linear-v1");
 await fs.writeFile(path.join(directory,"result.json"),JSON.stringify({adjusted,preserved,status:await evaluate("$('status').textContent"),error:await evaluate("$('status').className"),exceptions:browser.exceptions},null,2));
} finally {browser.close();}
