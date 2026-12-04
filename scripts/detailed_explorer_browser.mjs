// Visible pointer/keyboard walkthrough against the running local explorer.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import {openBrowser} from "./explorer_browser.mjs";
const [port="9231", url="http://127.0.0.1:8776/", directory="/tmp/r0-explorer126-workbench-evidence"] = process.argv.slice(2);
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
try {
  await waitFor("Object.keys(requestPresets).length > 0");
  for (const name of ["direct-forest-cpu", "probability-forest-cpu", "forest-resampling-cpu", "sampled-tree-ensemble-cpu"]) {
    await choose("request:"+name); await pointer("#generate"); await waitFor("!busy");
    assert.equal(await evaluate("document.getElementById('status').className"), "", await evaluate("document.getElementById('status').textContent"));
    await pointer('[data-view="mechanism"]'); await pointer("#tree-load"); await waitFor("!busy");
    assert.equal(await evaluate("document.getElementById('status').className"), "", await evaluate("document.getElementById('status').textContent"));
    assert.ok(await evaluate("treeWorkbench.trees.length > 0"));
    const soft = await evaluate("treeWorkbench.trees.findIndex(t=>t.semantics.kind==='soft')");
    if (soft >= 0) {
      await pointer("#tree-choice"); await key("Home");
      for(let i=0;i<soft;i++) await key("ArrowDown");
      await key("Enter"); await key("Tab");
    }
    assert.ok(await evaluate("document.querySelectorAll('#tree-diagram svg g[role=button]').length > 0"));
    await screenshot(name+"-trees.png");
    results.push({name,trees:await evaluate("treeWorkbench.trees.length"),soft:soft>=0});
  }
  await choose("request:observed-tree-ensemble-cpu"); await pointer("#generate"); await waitFor("!busy");
  await pointer('[data-view="mechanism"]');
  const rows = await evaluate("[current.view.rows.find(r=>r.role==='context').index,current.view.rows.find(r=>r.role==='query').index].join(',')");
  await enter("#observation-view-rows",rows);
  await pointer("#observation-view-load"); await waitFor("!busy");
  assert.equal(await evaluate("document.getElementById('status').className"), "", await evaluate("document.getElementById('status').textContent"));
  assert.equal(await evaluate("document.getElementById('observation-view-diagnostics').open"),false);
  assert.equal(await evaluate("observationView.learner_visible.context_targets[1]"),null);
  await screenshot("observations-learner.png");
  await pointer("#observation-view-diagnostics > summary");
  await screenshot("observations-diagnostic.png");
  await pointer("#observation-view-download"); await browser.downloaded("observation-diagnostic-view.json");
  await pointer("#tree-load"); await waitFor("!busy");
  assert.ok(await evaluate("treeWorkbench.clean_source && treeWorkbench.trees.every(t=>t.occupancy_scope.includes('privileged clean source'))"));
  await screenshot("observed-clean-source-trees.png");
  await choose("request:sampled-tree-ensemble-cpu"); await pointer("#generate"); await waitFor("!busy");
  await pointer('[data-view="mechanism"]');
  const identity = await evaluate("current.view.episode_id");
  await pointer("#difficulty-view-run"); await waitFor("!busy");
  assert.equal(await evaluate("document.getElementById('status').className"), "", await evaluate("document.getElementById('status').textContent"));
  assert.equal(await evaluate("current.view.episode_id"), identity);
  assert.ok(await evaluate("difficultyView.learners.length > 0"));
  assert.ok(await evaluate("document.getElementById('difficulty-view-notice').textContent.includes('Query rows are excluded')"));
  await screenshot("difficulty-diagnostics.png");
  await pointer("#difficulty-view-content details > summary");
  await pointer("#difficulty-view-download"); await browser.downloaded("context-probe-diagnostics.json");
  results.push({difficulty:await evaluate("difficultyView.capability"),status:await evaluate("difficultyView.status")});
  assert.equal(browser.exceptions.length,0);
  await fs.writeFile(directory+"/results.json",JSON.stringify(results,null,2));
  console.log("PASS: visible frozen/probability/fitted/soft tree diagrams and observation pipeline with context-only learner table and diagnostic download, privileged clean-source trees, bounded difficulty diagnostics and export");
} finally {browser.close();}
