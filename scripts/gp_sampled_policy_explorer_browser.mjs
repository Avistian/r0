// Actual visible controls: GP source, both references, pair archive and fixed replay.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import path from "node:path";
import {openBrowser} from "./explorer_browser.mjs";
const [port="9235",url="http://127.0.0.1:8789/",directory="/tmp/r0-gp-policy-browser-evidence"] = process.argv.slice(2);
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
const results={status:"RUNNING",url,steps:[]};
try {
  await waitFor("Object.keys(constructionExamples).length>0");
  const family=await evaluate("Array.from(document.getElementById('family').options).find(o=>o.text==='GP root DAG: functional linear / regression')?.value");
  assert.ok(family);
  await choose("#family",family);await action("#generate");
  const baseline=await evaluate("({episode:current.view.episode_id,archive:current.archive,task:current.view.recipe.task_id,population:current.view.recipe.recipe.source.population_id})");
  await action('[data-view="compare"]');
  await action("#intervention-load");
  await choose("#intervention-location","state_and_readout");
  await pointer("#policy-panel > summary");
  assert.equal(await evaluate("document.getElementById('policy-profile').value"),"explicit-typed-policy-r0-v1");
  assert.equal(await evaluate("document.getElementById('policy-create').disabled"),false);
  await choose("#policy-lifecycle","source-reference-population");
  await action("#policy-draft");await action("#policy-add-location");
  await action("#policy-create");
  const matched=await evaluate("current.intervention");
  assert.equal(matched.card.version,"sampled-gp-policy-pair-v1");
  assert.equal(matched.card.mode,"matched");
  assert.equal(matched.card.reference_population_id,baseline.population);
  assert.equal(await evaluate("current.view.episode_id"),baseline.episode);
  await action("#intervention-inspect");
  assert.equal(await evaluate("interventionTrace.after.kind"),"sampled_gp_policy");
  await screenshot("matched-original-reference.png");
  await action("#intervention-export");await browser.downloaded("causal-intervention-pair.zip");
  await action("#intervention-open");
  assert.equal(await evaluate("current.intervention.after_id"),matched.after_id);
  await action("#policy-activate");
  assert.equal(await evaluate("current.view.episode_id"),matched.after_id);
  assert.equal(await evaluate("document.getElementById('next').disabled"),true);
  assert.equal(await evaluate("document.getElementById('policy-create').disabled"),true);
  await screenshot("active-fixed-policy.png");
  await choose("#family","Linear");await choose("#family",family);
  assert.equal(await evaluate("document.getElementById('next').disabled"),true);
  await action("#generate");
  assert.equal(await evaluate("current.view.episode_id"),matched.after_id);
  results.steps.push({case:"matched_original_reference",before:baseline.episode,after:matched.after_id,population:baseline.population,trace:true,download:true,reopened:true,activated:true,replayed:true,next_disabled:true,nested_disabled:true});
  // Return through the saved archive UI, preserving the original source exactly.
  await pointer("#saved-data > summary");
  await enter("#archive-path",baseline.archive);await enter("#saved-id",String(baseline.task));await action("#open");
  assert.equal(await evaluate("current.view.episode_id"),baseline.episode);
  await action('[data-view="compare"]');await action("#intervention-load");
  if(!await evaluate("document.getElementById('policy-panel').open"))await pointer("#policy-panel > summary");
  await choose("#intervention-mode","population");await choose("#policy-lifecycle","independent-calibration-r0");
  await action("#policy-draft");await action("#policy-add-location");
  const draft=await evaluate("JSON.parse(document.getElementById('policy-json').value)");draft.reference_rows=9;
  await enter("#policy-json",JSON.stringify(draft,null,2));await action("#policy-create");
  const independent=await evaluate("current.intervention");
  assert.equal(independent.card.mode,"population");
  assert.notEqual(independent.card.reference_population_id,baseline.population);
  assert.notEqual(independent.card.intervention_population_id,baseline.population);
  assert.notEqual(independent.card.intervention_population_id,independent.card.reference_population_id);
  await screenshot("fresh-independent-reference.png");
  results.steps.push({case:"fresh_independent_reference",before:baseline.episode,after:independent.after_id,reference:independent.card.reference_population_id,population:independent.card.intervention_population_id});
  await choose("#family","Linear");await action("#generate");
  assert.equal(await evaluate("document.getElementById('next').disabled"),false);
  assert.equal(await evaluate("document.getElementById('policy-profile').options[0].disabled"),false);
  results.family_switch_restored=true;
  assert.equal(browser.exceptions.length,0);results.browser_exceptions=0;results.status="PASS";
  console.log(JSON.stringify(results));
} catch(error){results.status="FAIL";results.error=String(error);await screenshot("failure.png");throw error;}
finally {await fs.writeFile(path.join(directory,"results.json"),JSON.stringify(results,null,2));browser.close();}
