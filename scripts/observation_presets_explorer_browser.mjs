// Visible pointer/keyboard walkthrough against the running local explorer.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import {openBrowser} from "./explorer_browser.mjs";
const [port="9251", url="http://127.0.0.1:8796/", directory="/tmp/r0-observation-presets-browser"] = process.argv.slice(2);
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
const results=[];
async function ready(){await waitFor("!busy",120000);assert.equal(await evaluate("$('status').className"),"",await evaluate("$('status').textContent"));}
try {
 await waitFor("Object.keys(requestPresets).length>0");
 const names=await evaluate("Object.entries(requestPresets).filter(([name,p])=>p.request.observation).map(([name])=>name)");
 assert.equal(names.length,34);
 for (const name of names) {
  await choose("request:"+name);
  assert.equal(await evaluate("$('construction-panel').hidden"),true);
  await pointer("#generate");await ready();
  const id=await evaluate("current.view.episode_id");
  await pointer('[data-view="mechanism"]');
  await pointer("#observation-view-load");await ready();
  const before=await evaluate("JSON.stringify(observationView)");
  const view=JSON.parse(before);
  assert.ok(view.clean_source.available && view.mask.available,name);
  assert.equal(await evaluate("$('observation-view-diagnostics').open"),false);
  for(let i=0;i<view.rows.length;i++) if(view.row_roles[i]==="query")assert.equal(view.learner_visible.context_targets[i],null);
  await pointer("#observation-view-diagnostics > summary");
  assert.ok(await evaluate("$('observation-view-clean').textContent.length>0"));
  if(["ordered-observation-cpu","count-observations-cpu","simulator-mnar-cpu","sampled-observations-cpu"].includes(name)) {
   await evaluate("$('observation-view').scrollIntoView({block:'start'})");
   const shot=await send("Page.captureScreenshot",{captureBeyondViewport:false});
   await fs.writeFile(directory+"/"+name+".png",Buffer.from(shot.data,"base64"));
  }
  if(!await evaluate("$('saved-data').open"))await pointer("#saved-data > summary");
  assert.ok(await evaluate("$('archive-path').value.endsWith('.zip')"));
  await pointer("#open");await ready();
  assert.equal(await evaluate("current.view.episode_id"),id);
  await pointer('[data-view="mechanism"]');await pointer("#observation-view-load");await ready();
  assert.equal(await evaluate("JSON.stringify(observationView)"),before);
  results.push({name,episode_id:id,missing:view.mask.final_missing_cells,total:view.mask.total_cells,stages:view.stages.map(s=>s.kind),reopened:true});
  await fs.writeFile(directory+"/results.json",JSON.stringify(results,null,2));
 }
 assert.deepEqual(browser.exceptions,[]);
 console.log("PASS: all34 observation presets generated, inspected and reopened through visible controls; zero runtime exceptions");
} finally {await browser.close();}
