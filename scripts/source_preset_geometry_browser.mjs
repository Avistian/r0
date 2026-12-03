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
const results={status:"RUNNING",url,cases:[]};
try {
  await waitFor("Object.keys(constructionExamples).length>0");
  const names=await evaluate("Object.entries(constructionExamples).filter(([n,c])=>['recursive-population-dag','gp-root-dag'].includes(c.topology)).map(([n])=>n)");
  for(const name of names) {
    await choose("#family","Linear");await choose("#family","construction:"+name);
    const state=await evaluate(`(()=>{const c=parseRecipeJSON(document.getElementById('construction-controls').value),t=c.topology==='recursive-population-dag'?c.request.base.task:c.base.task;return {expected:[t.rows,t.features,t.task_type].map(String),actual:['rows','features','task-type'].map(id=>document.getElementById(id).value)};})()`);
    assert.deepEqual(state.actual,state.expected,name);results.cases.push(name);
  }
  await screenshot("source-preset-geometry.png");assert.equal(browser.exceptions.length,0);results.status="PASS";
} catch(error){results.status="FAIL";results.error=String(error);throw error;}
finally{await fs.writeFile(path.join(directory,"results.json"),JSON.stringify(results,null,2));browser.close();}
