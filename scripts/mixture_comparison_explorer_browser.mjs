// Visible pointer/keyboard walkthrough against the running local explorer.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import {execFileSync} from "node:child_process";
import {openBrowser} from "./explorer_browser.mjs";
const [port="9233", url="http://127.0.0.1:8798/", directory="/tmp/r0-mixture-comparison-browser-evidence"] = process.argv.slice(2);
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
const fixture=JSON.parse(execFileSync("python3",["scripts/run_check.py","python","-c",`import json,runpy
from dataclasses import replace
plan=runpy.run_path('tests/explorer/test_mixture_comparison.py')['_plan']
after=plan(30,70,total=200)
after=replace(after,strata=(replace(after.strata[0],request=replace(after.strata[0].request,seed=8)),replace(after.strata[1],key='c')))
print(json.dumps({'before':plan(60,40).to_json(),'after':plan(30,70).to_json(),'different':after.to_json()}))`],{encoding:"utf8",env:process.env}));
async function ready(){await waitFor("!busy");assert.equal(await evaluate("$('status').className"),"",await evaluate("$('status').textContent"));}
try {
 await waitFor("Object.keys(examples).length>0");
 await pointer("#mixture-view > summary");await pointer("#mixture-comparison > summary");
 await enter("#mixture-view-plan",fixture.before);await enter("#mixture-comparison-plan",fixture.after);
 await pointer("#mixture-comparison-run");await ready();
 const first=await evaluate("JSON.parse(mixtureComparisonJSON)");
 assert.deepEqual(first.strata.map(row=>[row.before_count,row.after_count]),[[60,30],[40,70]]);
 assert.equal(first.before_plan_json,fixture.before);assert.equal(first.after_plan_json,fixture.after);
 assert.equal(await evaluate("current"),null);
 await pointer("#mixture-comparison-download");await browser.downloaded("mixture-plan-comparison.json");
 await evaluate("$('mixture-comparison').scrollIntoView({block:'start'})");
 let shot=await send("Page.captureScreenshot",{captureBeyondViewport:false});await fs.writeFile(directory+"/quota-change.png",Buffer.from(shot.data,"base64"));
 await enter("#mixture-comparison-plan",fixture.different);await pointer("#mixture-comparison-run");await ready();
 const changed=await evaluate("JSON.parse(mixtureComparisonJSON)");
 assert.equal(changed.strata[0].request_changed,true);assert.equal(changed.strata[0].count_delta,0);
 assert.equal(changed.strata[1].presence,"removed");assert.equal(changed.strata[2].presence,"added");
 await evaluate("$('mixture-comparison').scrollIntoView({block:'start'})");shot=await send("Page.captureScreenshot",{captureBeyondViewport:false});await fs.writeFile(directory+"/source-and-total-change.png",Buffer.from(shot.data,"base64"));
 await enter("#mixture-comparison-plan","{}");await pointer("#mixture-comparison-run");await waitFor("!busy");
 assert.equal(await evaluate("$('status').className"),"error");assert.equal(await evaluate("mixtureComparisonJSON"),null);assert.equal(await evaluate("current"),null);
 assert.equal(browser.exceptions.length,0);
 await fs.writeFile(directory+"/results.json",JSON.stringify({cases:["60/40 to 30/70","different totals use own denominator","same key changed source","added/removed strata","invalid document clears export","no active dataset mutation"],before_plan_json:fixture.before,after_plan_json:fixture.after,changed_plan_json:fixture.different,exceptions:browser.exceptions},null,2));
 console.log("PASS: visible before/after comparison, source/total changes, exact document export, invalid document handling, no active dataset and zero browser exceptions");
}finally{browser.close();}
