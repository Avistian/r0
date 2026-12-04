// Visible pointer/keyboard walkthrough against the running local explorer.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import {openBrowser} from "./explorer_browser.mjs";
const [port="9233", url="http://127.0.0.1:8798/", directory="/tmp/r0-sampled-xgboost-browser-evidence"] = process.argv.slice(2);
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
async function ready() { await waitFor("!busy"); assert.equal(await evaluate("$('status').className"),"",await evaluate("$('status').textContent")); }
async function select(selector,value) {
 const index=await evaluate(`Array.from(document.querySelector(${JSON.stringify(selector)}).options).findIndex(o=>o.value===${JSON.stringify(value)})`);
 assert.ok(index>=0); await pointer(selector); await key("Home"); for(let i=0;i<index;i++) await key("ArrowDown"); await key("Enter"); await key("Tab"); await ready();
}
const results=[];
try {
 await waitFor("Object.keys(constructionExamples).length>0");
 await choose("construction:XGBoost sampled depth/count (pinned law)");
 await pointer("#generate"); await ready();
 const pinned=await evaluate("({id:current.view.episode_id,archive:current.archive,record:current.recipe_json,details:current.view.construction_details,task_id:current.view.recipe.task_id})");
 assert.equal(JSON.parse(pinned.record).recipe.version,"sampled-xgboost-functional-causal-v1");
 assert.equal(pinned.details.fits[0].parameter_prior.profile,"tabicl-pinned-depth-count-v1");
 await choose("construction:XGBoost sampled depth/count (r0 law)");
 await pointer("#next"); await ready();
 const switched=await evaluate("({record:current.recipe_json,id:current.view.episode_id,rows:current.view.rows,task:current.view.recipe.task_id})");
 assert.equal(JSON.parse(switched.record).recipe.parameter_samples[0][1].prior.profile,"r0-capped-exponential-xgboost-v1");
 assert.notDeepEqual(JSON.parse(switched.record).recipe,JSON.parse(pinned.record).recipe);
 await pointer("#next"); await ready();
 assert.deepEqual(await evaluate("JSON.parse(current.recipe_json).recipe"),JSON.parse(switched.record).recipe);
 assert.equal(BigInt(await evaluate("current.view.recipe.task_id")),BigInt(switched.task)+1n);
 assert.notDeepEqual(await evaluate("current.view.rows"),switched.rows);
 results.push({case:"switch pinned to r0 then Next constructs selected source; following Next retains exact fit",episode_id:await evaluate("current.view.episode_id")});
 await choose("construction:XGBoost sampled depth/count (pinned law)");
 await pointer("#generate"); await ready();
 Object.assign(pinned,await evaluate("({id:current.view.episode_id,archive:current.archive,record:current.recipe_json,details:current.view.construction_details,task_id:current.view.recipe.task_id})"));

 await pointer("#construction-panel > summary"); await pointer("#sampled-xgb-controls > summary"); await pointer("#sampled-xgb-load"); await ready();
 assert.equal(await evaluate("$('sampled-xgb-profile').value"),"tabicl-pinned-depth-count-v1");
 assert.equal(await evaluate("current.view.episode_id"),pinned.id);
 await screenshot("pinned-sampled-fit.png");
 await select("#sampled-xgb-profile","r0-capped-exponential-xgboost-v1");
 await enter("#sampled-xgb-depth-rate","1.2"); await enter("#sampled-xgb-count-rate","1.3");
 await enter("#sampled-xgb-depth-cap","3"); await enter("#sampled-xgb-count-cap","2");
 await pointer("#sampled-xgb-apply"); await ready();
 assert.equal(await evaluate("current.view.episode_id"),pinned.id);
 assert.equal(await evaluate("JSON.parse($('construction-controls').value).priors[0].prior.depth_rate"),1.2);
 await pointer("#construct"); await ready();
 const sampled=await evaluate("({id:current.view.episode_id,archive:current.archive,record:current.recipe_json,details:current.view.construction_details,task_id:current.view.recipe.task_id})");
 assert.equal(sampled.details.fits[0].parameter_prior.depth_rate,1.2);
 assert.equal(sampled.details.fits[0].parameter_prior.profile,"r0-capped-exponential-xgboost-v1");
 assert.notEqual(sampled.id,pinned.id);
 await screenshot("r0-sampled-fit.png");
 await select("#sampled-xgb-profile","fixed"); await pointer("#sampled-xgb-apply"); await ready();
 assert.equal(await evaluate("JSON.parse($('construction-controls').value).topology"),"xgboost-fitted");
 assert.equal(await evaluate("current.view.episode_id"),sampled.id);
 await pointer("#saved-data > summary"); await enter("#archive-path",sampled.archive); await enter("#saved-id",String(sampled.task_id));
 await pointer("#open"); await ready(); assert.equal(await evaluate("current.recipe_json"),sampled.record);
 await enter("#replay-record",sampled.record); await pointer("#replay"); await ready();
 assert.equal(await evaluate("current.view.episode_id"),sampled.id);
 assert.equal(await evaluate("current.recipe_json"),sampled.record);
 assert.deepEqual(await evaluate("current.view.construction_details"),sampled.details);
 const beforeNext=await evaluate("({rows:current.view.rows,id:current.view.episode_id,task:current.view.recipe.task_id})");
 await pointer("#next"); await ready();
 assert.notEqual(await evaluate("current.view.episode_id"),beforeNext.id);
 assert.equal(BigInt(await evaluate("current.view.recipe.task_id")),BigInt(beforeNext.task)+1n);
 assert.deepEqual(await evaluate("JSON.parse(current.recipe_json).recipe"),JSON.parse(sampled.record).recipe);
 assert.notDeepEqual(await evaluate("current.view.rows"),beforeNext.rows);
 assert.deepEqual(await evaluate("current.view.construction_details"),sampled.details);
 results.push({case:"Next preserves frozen fit despite fixed-plan draft, increments task and changes rows",episode_id:await evaluate("current.view.episode_id")});

 results.push({case:"actual sampled fits, load/apply unchanged active dataset, pinned/r0 laws, fixed draft, archive/replay exact receipts",pinned,sampled});
 assert.equal(browser.exceptions.length,0);
 for(const [name,value] of Object.entries({pinned,sampled})) {
  await fs.writeFile(directory+"/"+name+"-record.json",value.record);
  await fs.writeFile(directory+"/"+name+"-details.json",JSON.stringify(value.details,null,2));
  value.record=name+"-record.json";value.details=name+"-details.json";
 }
 await fs.writeFile(directory+"/results.json",JSON.stringify(results,null,2));
 console.log("PASS: sampled XGBoost actual fits, parameter controls read-only until construct, pinned/r0 laws, fixed draft, archive/open/replay preserved receipts; no browser exceptions");
} finally {browser.close();}
