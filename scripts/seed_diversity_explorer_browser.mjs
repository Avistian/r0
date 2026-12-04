// Actual visible controls: GP source, both references, pair archive and fixed replay.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import path from "node:path";
import {openBrowser} from "./explorer_browser.mjs";
const [port="9235",url="http://127.0.0.1:8789/",directory="/tmp/r0-seed-diversity-browser-evidence"] = process.argv.slice(2);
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
 await choose("#family","Linear");await action("#generate");
 const active=await evaluate("current.view.episode_id");
 await pointer("#seed-diversity-panel > summary");await action("#seed-diversity-load");
 await pointer("#seed-diversity-panel details > summary");
 const recipe={rows:16,context_rows:8,features:2,signal_features:2,active_features:1,split:0,noise_ratio:0,task_type:"regression",classes:0,separation:1,class_offsets:[],version:"linear-v1"};
 await enter("#seed-diversity-request",JSON.stringify({recipe}));
 await enter("#seed-diversity-seeds","9007199254740993,9007199254740995");
 await action("#seed-diversity-run");
 const campaign=await evaluate("seedDiversity");assert.equal(campaign.completed,2);assert.equal(campaign.failed,0);
 assert.deepEqual(campaign.cases.map(c=>c.seed),["9007199254740993","9007199254740995"]);
 assert.equal(campaign.cases[0].effective_request.seed,"9007199254740993");
 assert.notEqual(campaign.cases[0].episode_id,campaign.cases[1].episode_id);
 assert.equal(await evaluate("current.view.episode_id"),active);
 await action("#seed-diversity-download");await browser.downloaded("seed-comparison.json");
 const exact=await fs.readFile(path.join(directory,"seed-comparison.json"),"utf8");assert.match(exact,/"seed": 9007199254740993/);
 await screenshot("explicit-large-seeds.png");
 results.success={seeds:campaign.seeds,completed:campaign.completed,report_path:campaign.report_path,active_unchanged:true,download:true};
 await enter("#seed-diversity-request",JSON.stringify({recipe:{rows:0}}));await enter("#seed-diversity-seeds","1,2");await action("#seed-diversity-run");
 const failed=await evaluate("seedDiversity");assert.equal(failed.failed,2);assert.ok(failed.cases.every(c=>c.error&&c.attempt_records.length>0&&c.resources.returncode!==0));
 assert.equal(await evaluate("current.view.episode_id"),active);await screenshot("retained-failures.png");results.failures={count:2,report_path:failed.report_path,attempts_retained:true};
 assert.equal(browser.exceptions.length,0);results.browser_exceptions=0;results.status="PASS";console.log(JSON.stringify(results));
}catch(error){results.status="FAIL";results.error=String(error);await screenshot("failure.png");throw error;}
finally{await fs.writeFile(path.join(directory,"results.json"),JSON.stringify(results,null,2));browser.close();}
