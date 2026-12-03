// Visible pointer/keyboard walkthrough against the running local explorer.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import {openBrowser} from "./explorer_browser.mjs";
const [port="9231", url="http://127.0.0.1:8775/", directory="/tmp/r0-explorer126-coverage-browser"] = process.argv.slice(2);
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
try {
  await waitFor("Object.keys(requestPresets).length > 0");
  await choose("request:mlp-population-forest-mixture-cpu");
  await pointer("#generate");
  assert.ok(await evaluate("document.getElementById('family').disabled"));
  await waitFor("!busy");
  assert.equal(await evaluate("current.coverage_preview.position"),0);
  assert.equal(await evaluate("document.getElementById('task-id').value"),"0");
  await pointer("#saved-data > summary"); await pointer("#open"); await waitFor("!busy");
  assert.equal(await evaluate("document.getElementById('task-id').value"),"0");
  await pointer("#next"); await waitFor("!busy");
  assert.equal(await evaluate("current.coverage_preview.position"),1);
  await pointer("#replay"); await waitFor("!busy");
  assert.equal(await evaluate("document.getElementById('task-id').value"),"1");
  await pointer("#next"); await waitFor("!busy");
  assert.equal(await evaluate("current.coverage_preview.position"),2);
  assert.equal(await evaluate("JSON.parse(current.training_request_json).start"),await evaluate("current.coverage_preview.task_id"));
  await pointer("#sampling-receipt-download"); await browser.downloaded("sampling-receipt.json");
  assert.equal(await evaluate("document.getElementById('status').className"), "");
  assert.equal(browser.exceptions.length,0);
  await screenshot("coverage-reopen-next.png");
  console.log("PASS: coverage positions survive saved open and replay, next advances one schedule position, busy selector locked, source request and sampling receipt exported");
} finally {browser.close();}
