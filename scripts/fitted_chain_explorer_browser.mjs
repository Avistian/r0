// Genuine pointer/keyboard qualification; Runtime evaluation only reads or scrolls DOM.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import path from "node:path";
import {openBrowser} from "./explorer_browser.mjs";
const [port="9235",url="http://127.0.0.1:8789/",directory="/tmp/r0-fitted-chain-browser",manifestPath] = process.argv.slice(2);
assert.ok(manifestPath,"Provide the manifest from scripts/fitted_chain_fixture.py as argument four");
const manifest=JSON.parse(await fs.readFile(manifestPath,"utf8"));
const expectedVersions=new Set(["fitted-functional-causal-v1","sampled-fitted-functional-causal-v1","population-fitted-functional-causal-v1","sampled-population-fitted-functional-causal-v1","xgboost-fitted-functional-causal-v1","sampled-xgboost-functional-causal-v1"]);
assert.deepEqual(new Set(manifest.sources.map(s=>s.version)),expectedVersions);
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

async function reveal(selector) {
  for(let i=0;i<8;i++) {
    const closed=await evaluate(`(() => {let e=document.querySelector(${JSON.stringify(selector)}),answer=null;while(e){if(e.tagName==='DETAILS'&&!e.open)answer=e;e=e.parentElement;}return answer?.id||null;})()`);
    if(!closed)return;
    await pointer(`#${closed} > summary`);
  }
  throw new Error("Unresolved closed ancestor: "+selector);
}
async function openSaved(source) {
  await reveal("#archive-path");
  await enter("#archive-path",source.archive);await enter("#saved-id",String(source.task_id));
  await action("#open");
  assert.equal(await evaluate("current.view.episode_id"),source.episode_id);
}
async function prepareChain() {
  await action('[data-view="compare"]');await reveal("#chain-load");
  assert.equal(await evaluate("document.getElementById('chain-load').disabled"),false);
  await action("#chain-load");
  return await evaluate("JSON.parse(document.getElementById('chain-policy').value)");
}
const results={status:"RUNNING",url,controls:[],steps:[]};
try {
  await waitFor("Object.keys(constructionExamples).length>0");
  for(const source of manifest.sources) {
    await openSaved(source);
    const record=await evaluate("current.view.recipe");
    assert.equal(record.recipe.version,source.version);
    const draft=await prepareChain();
    assert.equal(draft.bounds_lifecycle,"source-reference-population");
    assert.equal(String(draft.reference_seed),String(record.seed));
    assert.equal(String(draft.reference_task_id),String(record.task_id));
    assert.equal(draft.reference_rows,record.recipe.task.rows);
    results.controls.push({version:source.version,episode_id:source.episode_id,reference_seed:draft.reference_seed,reference_task_id:draft.reference_task_id});
  }
  // Exercise the easy creation route independently of the pre-created fixture archives.
  await choose("#family","construction:Population fit: support-only dt regression (r0)");
  await reveal("#construction-controls");
  const controls=await evaluate("JSON.parse(document.getElementById('construction-controls').value)");
  controls.skeleton.task.rows=16;controls.skeleton.task.context_rows=8;
  await enter("#construction-controls",JSON.stringify(controls,null,2));
  await action("#generate");
  const original=await evaluate("({id:current.view.episode_id,recipe:current.view.recipe.recipe,record:current.recipe_json})");
  assert.equal(original.recipe.version,"population-fitted-functional-causal-v1");
  assert.equal(original.recipe.population,"support-only");
  assert.equal(original.recipe.task.rows,16);
  results.created={preset:"Population fit: support-only dt regression (r0)",episode_id:original.id};
  await prepareChain();
  await choose("#chain-basis","origin");await action("#chain-append");
  const first=await evaluate("current.view.recipe.recipe");
  assert.equal(first.steps.length,1);assert.deepEqual(first.origin,original.recipe);
  await choose("#chain-basis","current");await action("#chain-append");
  const saved=await evaluate("({id:current.view.episode_id,archive:current.archive,task:current.view.recipe.task_id,record:current.recipe_json,recipe:current.view.recipe.recipe})");
  assert.equal(saved.recipe.steps.length,2);
  assert.deepEqual(saved.recipe.origin,original.recipe);
  assert.deepEqual(saved.recipe.steps.map(s=>s.basis),["origin","current"]);
  assert.deepEqual(saved.recipe.steps[1].policy.bounds[0].minimum,saved.recipe.steps[1].policy.bounds[0].maximum);
  assert.equal(await evaluate("document.getElementById('next').disabled"),true);
  await screenshot("fitted-chain-controls.png");
  await action('[data-view="mechanism"]');
  await enter("#graph-rows","9,2,9");await action("#graph");
  const trace=await evaluate("generationGraph");
  assert.equal(trace.kind,"intervention_chain");assert.deepEqual(trace.rows,[9,2,9]);
  assert.deepEqual([...new Set(trace.nodes.map(n=>n.id.split(":")[0]))],["origin","parent","current"]);
  await screenshot("fitted-chain-trace.png");
  results.trace={kind:trace.kind,rows:trace.rows,nodes:trace.nodes.length,scopes:["origin","parent","current"]};
  await action('[data-view="compare"]');await reveal("#chain-download");
  await action("#chain-download");await browser.downloaded("intervention-chain-record.json");
  assert.equal(await fs.readFile(path.join(directory,"intervention-chain-record.json"),"utf8"),saved.record);
  await action("#chain-replay");assert.equal(await evaluate("current.view.episode_id"),saved.id);
  await openSaved({archive:saved.archive,task_id:saved.task,episode_id:saved.id});
  assert.equal(await evaluate("current.recipe_json"),saved.record);
  await action('[data-view="compare"]');await reveal("#chain-reset");
  await action("#chain-reset");assert.equal(await evaluate("current.recipe_json"),original.record);
  results.steps.push({case:"support_two_step_chain",original:original.id,chain:saved.id,complete_origin_retained:true,ordered_basis:["origin","current"],exact_download:true,reopened:true,replayed:true,reset:true});
  // The separately fitted archive uses a different declared query identity.
  await openSaved(manifest.support);const supportDraft=await prepareChain();
  const support=await evaluate("current.view.recipe.recipe");
  assert.equal(support.fit_seed,37);assert.equal(support.fit_task_id,41);
  assert.equal(String(supportDraft.reference_seed),"43");assert.equal(String(supportDraft.reference_task_id),"47");
  results.distinct_fit_query={fit:[37,41],query:["43","47"]};
  assert.equal(browser.exceptions.length,0);results.browser_exceptions=0;results.status="PASS";
  console.log(JSON.stringify(results));
} catch(error){results.status="FAIL";results.error=String(error);await screenshot("failure.png");throw error;}
finally{await fs.writeFile(path.join(directory,"results.json"),JSON.stringify(results,null,2));browser.close();}
