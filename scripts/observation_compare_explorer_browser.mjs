// Actual visible controls: observation alternatives on an unchanged source.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import path from "node:path";
import {openBrowser} from "./explorer_browser.mjs";
const [port="9235",url="http://127.0.0.1:8789/",directory="/tmp/r0-observation-compare-browser-evidence"] = process.argv.slice(2);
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
 await choose("#family","Linear");await action("#generate");
 const baseline=await evaluate("({id:current.view.episode_id,rows:current.view.total_rows})");
 await action('[data-view="mechanism"]');await pointer("#observation-compare-panel > summary");
 await action("#observation-compare-prepare");
 await pointer("#observation-compare-panel details > summary");
 const initial=await evaluate("JSON.parse(document.getElementById('observation-compare-document').value)");
 for(const probability of [0,1]){
   await enter("#observation-compare-document",JSON.stringify({...initial,probability}));
   await action("#observation-compare-run");
   const report=await evaluate("observationComparison");
   assert.equal(report.after.counts[0].missing,probability*baseline.rows);
   assert.equal(await evaluate("current.view.episode_id"),baseline.id);
   assert.equal(await evaluate("document.getElementById('observation-compare-truth').open"),false);
   results.cases.push({mode:"mcar",probability,missing:report.after.counts[0].missing,rows:baseline.rows,source:report.source_episode_id});
 }
 await screenshot("mcar-extreme-counts.png");
 for(const mode of ["mar","mnar-target"]){
   await choose("#observation-compare-mode",mode);await action("#observation-compare-mask");
   const document=await evaluate("JSON.parse(document.getElementById('observation-compare-document').value)");
   await enter("#observation-compare-document",JSON.stringify({...document,intercept:1000}));await action("#observation-compare-run");
   const report=await evaluate("observationComparison");assert.equal(report.after.counts[0].missing,baseline.rows);
   results.cases.push({mode,missing:report.after.counts[0].missing});
 }
 await action("#observation-compare-download");await browser.downloaded("observation-comparison.json");
 const downloaded=JSON.parse(await fs.readFile(path.join(directory,"observation-comparison.json"),"utf8"));
 assert.equal(downloaded.document.mode,"mnar-target");assert.equal(downloaded.episode_id,baseline.id);
 await choose("#observation-compare-mode","mnar-latent");await action("#observation-compare-mask");
 await pointer("#observation-compare-run");await waitFor("!busy");
 assert.match(await evaluate("document.getElementById('status').textContent"),/retained validated latent driver/);
 assert.equal(await evaluate("current.view.episode_id"),baseline.id);results.latent_driver_refused=true;
 await screenshot("explicit-latent-refusal.png");
 await choose("#family","training:random");
 await pointer("#training-settings > summary");
 await enter("#training-request",await fs.readFile("configs/generation/ordered-observation-cpu.json","utf8"));
 await action("#generate");await action('[data-view="mechanism"]');
 if(!await evaluate("document.getElementById('observation-compare-panel').open"))await pointer("#observation-compare-panel > summary");
 await action("#observation-compare-prepare");await action("#observation-compare-run");
 const same=await evaluate("observationComparison");assert.deepEqual(same.before,same.after);
 const draft=await evaluate("JSON.parse(document.getElementById('observation-compare-document').value)");
 draft.stages[0].controls.specs[0].parameters[0][1]=2;
 await enter("#observation-compare-document",JSON.stringify(draft));await action("#observation-compare-run");
 const edited=await evaluate("observationComparison");assert.notDeepEqual(edited.after.inputs,same.after.inputs);assert.deepEqual(edited.before,same.before);
 await screenshot("edited-retained-pipeline.png");
 results.pipeline={replay_exact:true,edited_values_differ:true,source_unchanged:true,source:edited.source_episode_id};
 assert.equal(browser.exceptions.length,0);results.browser_exceptions=0;results.download=true;results.status="PASS";console.log(JSON.stringify(results));
}catch(error){results.status="FAIL";results.error=String(error);await screenshot("failure.png");throw error;}
finally{await fs.writeFile(path.join(directory,"results.json"),JSON.stringify(results,null,2));browser.close();}
