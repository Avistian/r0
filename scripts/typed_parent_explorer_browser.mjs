// Visible pointer/keyboard walkthrough against the running local explorer.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import {openBrowser} from "./explorer_browser.mjs";
const [port="9234", url="http://127.0.0.1:8788/", directory="/tmp/r0-typed-parent-browser-evidence"] = process.argv.slice(2);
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
async function ready() { await waitFor("!busy"); assert.equal(await evaluate("document.getElementById('status').className"),"",await evaluate("document.getElementById('status').textContent")); }
async function expand(selector) {if (!await evaluate(`document.querySelector(${JSON.stringify(selector)}).open`)) await pointer(selector+" > summary");}
try {
  await waitFor("Object.keys(constructionExamples).some(k=>k.startsWith('Parent topology:'))");
  const inventory=await evaluate("Array.from(document.getElementById('family').options).filter(o=>o.text.startsWith('Parent topology:')).map(o=>o.text)");
  assert.equal(inventory.length,12);
  for (const [source,family] of [["tabiclv2","functional"],["mitra2","native"],["extension","converted"],["tabiclv2","native-vector"]]) {
    const name=`Parent topology: ${source} / ${family}`;
    await choose("construction:"+name);
    await expand("#construction-panel");
    await enter("#exploration-limits","{}");
    await expand("#topology-workbench");
    await pointer("#topology-load"); await ready();
    assert.equal(await evaluate("document.getElementById('topology-size').value"),"retained");
    assert.deepEqual(await evaluate("JSON.parse(document.getElementById('topology-parents').value)"),[[],[],[0,1]]);
    assert.equal(await evaluate("JSON.parse(document.getElementById('topology-composition').value).source"),source);
    assert.deepEqual(await evaluate("JSON.parse(document.getElementById('exploration-limits').value)"),{});
    await pointer("#topology-apply"); await ready();
    assert.equal(await evaluate("JSON.parse(document.getElementById('construction-controls').value).request.version"),"typed-parent-topology-request-r0-v1");
    await pointer("#topology-adopt-caps"); await ready();
    const cap=await evaluate("JSON.parse(document.getElementById('exploration-limits').value).working_bytes");
    assert.equal(cap,(family==="converted"?9:family==="functional"?3:2)*1024**3);
    await pointer("#generate"); await ready();
    const retained=await evaluate("({id:current.view.episode_id,archive:current.archive,record:current.recipe_json,task_id:current.view.recipe.task_id})");
    const recipe=JSON.parse(retained.record).recipe;
    assert.equal(recipe.version,"sampled-typed-parent-topology-r0-v1");
    assert.equal(recipe.request.composition.source,source);
    assert.equal(recipe.request.family,family);
    await pointer("#topology-records"); await ready();
    assert.equal(await evaluate("JSON.parse(document.getElementById('topology-archive').value).recipe.version"),recipe.version);
    await expand("#saved-data");
    await enter("#archive-path",retained.archive);await enter("#saved-id",String(retained.task_id));
    await pointer("#open");await ready();
    assert.equal(await evaluate("current.view.episode_id"),retained.id);
    await enter("#replay-record",retained.record);await pointer("#replay");await ready();
    assert.equal(await evaluate("current.view.episode_id"),retained.id);
    await pointer("#topology-records");await ready();
    await screenshot(`${source}-${family}.png`);
    results.push({source,family,status:"PASS",episode_id:retained.id,archive:retained.archive,explicit_admission_cap_bytes:cap,peak_memory:"NOT_MEASURED",operations:["visible picker","load controls","apply retained parents","explicit adopt caps","generate/save","inspect retained construction","open","replay"]});
    await fs.writeFile(directory+"/results.json",JSON.stringify({inventory,cases:results,exceptions:browser.exceptions},null,2));
    console.log(JSON.stringify(results.at(-1)));
  }
  assert.equal(browser.exceptions.length,0);
  await evaluate("document.getElementById('topology-parent-label').scrollIntoView({block:'start'})");
  let shot=await send("Page.captureScreenshot",{captureBeyondViewport:false});
  await fs.writeFile(directory+"/typed-parent-controls.png",Buffer.from(shot.data,"base64"));
  await pointer("#construction-panel > summary");
  await evaluate("document.getElementById('family').scrollIntoView({block:'start'})");
  shot=await send("Page.captureScreenshot",{captureBeyondViewport:false});
  await fs.writeFile(directory+"/typed-parent-dataset.png",Buffer.from(shot.data,"base64"));
} catch(error) {await screenshot("failure.png");throw error;} finally {browser.close();}
