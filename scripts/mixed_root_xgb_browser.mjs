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
const results={status:"RUNNING",url};
try {
  await waitFor("Object.keys(constructionExamples).length>0");
  await choose("#family","Linear");
  await choose("#family","construction:Population XGBoost: support-only · mixed vector root → fitted numeric descendant");
  assert.deepEqual(await evaluate("['seed','task-id'].map(id=>document.getElementById(id).value)"),["71","73"]);
  await action("#generate");
  assert.equal(await evaluate("current.view.recipe.recipe.version"),"population-xgboost-graph-v1");
  assert.equal(await evaluate("current.view.recipe.recipe.population"),"support-only");
  assert.deepEqual(await evaluate("current.view.recipe.recipe.fits.map(fit=>fit.node)"),[1]);
  assert.deepEqual(await evaluate("current.view.recipe.recipe.base.nodes[0].domains.map(domain=>domain.kind)"),["binary","continuous"]);
  await screenshot("population-xgboost-create.png");assert.equal(browser.exceptions.length,0);results.status="PASS";
} catch(error){results.status="FAIL";results.error=String(error);throw error;}
finally{await fs.writeFile(path.join(directory,"results.json"),JSON.stringify(results,null,2));browser.close();}
