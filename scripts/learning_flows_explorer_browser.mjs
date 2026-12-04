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
  await choose("#family","Linear"); await action("#generate");
  const active=await evaluate("({id:current.view.episode_id,record:current.recipe_json})");
  await action('[data-view="mechanism"]');
  await pointer("#learning-examples > summary");
  await action("#learn-flows-run");
  assert.equal(await evaluate("current.view.episode_id"),active.id);
  assert.equal(await evaluate("current.recipe_json"),active.record);
  assert.equal(await evaluate("document.getElementById('learn-flow-truth').open"),false);
  assert.match(await evaluate("document.getElementById('learn-mask-table').textContent"),/withheld/);
  const packet=await evaluate("learningFlowPacket");
  assert.deepEqual(packet.cases.imputed.learner_rows[0].inputs,[0,0]);
  assert.deepEqual(packet.cases.affine_clip.learner_rows[0].inputs,[0,3]);
  assert.deepEqual(packet.cases.clip_affine.learner_rows[0].inputs,[0,5]);
  assert.deepEqual(packet.cases.clamp_then_soft.learner_rows[0].inputs,[10,4]);
  await choose("#learn-mask-answer","both-zero"); await action("#learn-flows-check");
  assert.match(await evaluate("document.getElementById('learn-mask-feedback').textContent"),/Try again/);
  await choose("#learn-mask-answer","unknown");
  await choose("#learn-order-answer","ordered");
  await choose("#learn-basis-answer","basis");
  const shownFit=await evaluate("Object.fromEntries(Array.from(document.querySelectorAll('#learn-fit-table tr')).map(row=>Array.from(row.cells).map(cell=>cell.textContent)))");
  await enter("#learn-fit-answer",String((6-Number(shownFit["Original center"]))/Number(shownFit["Original scale"])));
  await action("#learn-flows-check");
  for(const name of ["mask","order","basis","fit"]) assert.match(await evaluate(`document.getElementById('learn-${name}-feedback').textContent`),/^Correct/);
  await pointer("#learn-flows article:nth-of-type(1) details > summary");
  await screenshot("mask-and-learner-boundary.png");
  await pointer("#learn-flows article:nth-of-type(4) details > summary");
  await screenshot("fixed-fit-exercise.png");
  await pointer("#learn-flow-truth > summary");
  await action("#learn-flows-download");
  await browser.downloaded("r0-learning-flows-diagnostic.json");
  const saved=JSON.parse(await fs.readFile(path.join(directory,"r0-learning-flows-diagnostic.json"),"utf8"));
  assert.equal(saved.cases.clean.record_json,packet.cases.clean.record_json);
  for(const c of Object.values(saved.cases))assert.equal(c.learner_rows.find(r=>r.role==="query").label,null);
  assert.equal(browser.exceptions.length,0);
  results.status="PASS";results.active_unchanged=true;results.exercises=4;results.learner_query_labels="withheld";results.diagnostic_download=true;results.browser_exceptions=0;
  console.log(JSON.stringify(results));
} catch(error){results.status="FAIL";results.error=String(error);await screenshot("failure.png");throw error;}
finally{await fs.writeFile(path.join(directory,"results.json"),JSON.stringify(results,null,2));browser.close();}
