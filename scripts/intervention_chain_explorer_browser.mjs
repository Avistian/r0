// Actual pointer/keyboard walkthrough of retained ordinary causal policy chains.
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
const results={status:"RUNNING",url,steps:[]};
try {
  await waitFor("Object.keys(constructionExamples).length>0");
  await choose("#family","Causal chain example (linear fork)");
  const authored=await evaluate("document.getElementById('recipe').value");
  const integral=authored.replaceAll("1.25", "1.0").replaceAll("1.75", "2.0").replaceAll("2.25", "3.0").replaceAll("1.5", "2.0");
  assert.notEqual(integral,authored);
  await pointer("#manual-settings > summary");
  await pointer("#manual-settings details > summary");
  await enter("#recipe",integral);await waitFor("!busy");
  await enter("#rows","40");await waitFor("!busy");
  assert.match(await evaluate("document.getElementById('recipe').value"), /1\.0/);
  await action("#generate");
  assert.match(await evaluate("current.recipe_json"), /1\.0/);
  results.steps.push({manual_integral_float:"preserved through textarea, row edit and generation"});
  const original=await evaluate("({id:current.view.episode_id,archive:current.archive,task:current.view.recipe.task_id})");
  await action('[data-view="compare"]');await pointer("#chain-panel > summary");
  await action("#chain-load");await choose("#chain-basis","origin");await action("#chain-append");
  const first=await evaluate("current.view.recipe.recipe");
  assert.equal(first.steps.length,1);assert.equal(first.steps[0].basis,"origin");
  await choose("#chain-basis","current");await action("#chain-append");
  const second=await evaluate("({id:current.view.episode_id,recipe:current.view.recipe.recipe})");
  assert.equal(second.recipe.steps.length,2);
  assert.deepEqual(second.recipe.steps[1].policy.bounds[0].minimum,second.recipe.steps[1].policy.bounds[0].maximum);
  const draft=await evaluate("JSON.parse(document.getElementById('chain-policy').value)");
  await enter("#chain-policy",'{"profile":"wrong"}');await pointer("#chain-append");await waitFor("!busy",120000);
  assert.equal(await evaluate("document.getElementById('status').className"),"error");
  assert.equal(await evaluate("current.view.episode_id"),second.id);
  draft.kind="soft";delete draft.locations;draft.parameter_laws=[{node:0,path:["matrix"],family:"choice-r0",choices:[-3.0]}];
  await enter("#chain-policy",JSON.stringify(draft,null,2));await action("#chain-append");
  const third=await evaluate("({id:current.view.episode_id,archive:current.archive,task:current.view.recipe.task_id,record:current.recipe_json,recipe:current.view.recipe.recipe,rows:current.view.rows})");
  assert.equal(third.recipe.steps.length,3);
  assert.equal(await evaluate("document.getElementById('next').disabled"),true);
  await choose("#family","Linear");
  await choose("#family","Causal chain example (linear fork)");
  assert.equal(await evaluate("document.getElementById('next').disabled"),true);
  for(const id of ["mechanism-load","intervention-load","policy-create","pair-create","curve","tree-load","difficulty-view-curve"])assert.equal(await evaluate(`document.getElementById(${JSON.stringify(id)}).disabled`),true,id);
  await screenshot("ordered-chain-controls.png");
  await action('[data-view="mechanism"]');
  await enter("#graph-rows","9,2,9");await action("#graph");
  const trace=await evaluate("generationGraph");
  assert.equal(trace.kind,"intervention_chain");assert.deepEqual(trace.rows,[9,2,9]);
  assert.deepEqual([...new Set(trace.nodes.map(n=>n.id.split(":")[0]))],["origin","parent","current"]);
  assert.deepEqual(trace.nodes.find(n=>n.id==="parent:inputs").values,trace.nodes.find(n=>n.id==="current:inputs").values);
  await screenshot("chain-generation-trace.png");
  results.trace={scopes:3,rows:trace.rows,nodes:trace.nodes.length,prior_clamp_retained:true};
  await action('[data-view="compare"]');
  await action("#chain-download");await browser.downloaded("intervention-chain-record.json");
  assert.equal(await fs.readFile(path.join(directory,"intervention-chain-record.json"),"utf8"),third.record);
  await action("#chain-replay");assert.equal(await evaluate("current.view.episode_id"),third.id);
  await pointer("#saved-data > summary");await enter("#archive-path",third.archive);await enter("#saved-id",String(third.task));await action("#open");
  assert.equal(await evaluate("current.view.episode_id"),third.id);
  await action('[data-view="compare"]');
  if(!await evaluate("document.getElementById('chain-panel').open"))await pointer("#chain-panel > summary");
  await action("#chain-reset");assert.equal(await evaluate("current.view.episode_id"),original.id);
  results.steps.push({case:"functional_three_step_chain",original:original.id,chain:third.id,ordered_basis:third.recipe.steps.map(s=>s.basis),failure_preserved_parent:true,exact_download:true,reopened:true,replayed:true,reset:true});
  await choose("#family","construction:Native mixed graph (authored)");await action("#generate");
  const native=await evaluate("current.view.episode_id");
  await action('[data-view="compare"]');
  if(!await evaluate("document.getElementById('chain-panel').open"))await pointer("#chain-panel > summary");
  await action("#chain-load");await action("#chain-append");
  assert.equal(await evaluate("current.view.recipe.recipe.origin.version"),"native-causal-v1");
  await screenshot("native-chain-controls.png");
  await action('[data-view="mechanism"]');await action("#graph");
  const nativeTrace=await evaluate("generationGraph");
  assert.equal(nativeTrace.kind,"intervention_chain");assert.equal(nativeTrace.chain.steps,1);
  assert.equal(nativeTrace.chain.origin_episode_id,nativeTrace.chain.parent_episode_id);
  assert.equal(await evaluate("document.getElementById('graph-component').value"),"");
  results.native_trace={nodes:nativeTrace.nodes.length,parent_is_origin:true};
  results.steps.push({case:"native_authored_chain",original:native,chain:await evaluate("current.view.episode_id")});
  await choose("#family","Linear");await action("#generate");
  assert.equal(await evaluate("document.getElementById('next').disabled"),false);
  assert.equal(await evaluate("document.getElementById('chain-load').disabled"),true);
  results.family_switch_restored=true;
  assert.equal(browser.exceptions.length,0);results.browser_exceptions=0;results.status="PASS";
  console.log(JSON.stringify(results));
} catch(error){results.status="FAIL";results.error=String(error);await screenshot("failure.png");throw error;}
finally{await fs.writeFile(path.join(directory,"results.json"),JSON.stringify(results,null,2));browser.close();}
