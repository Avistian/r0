// Visible pointer/keyboard walkthrough against the running local explorer.
import assert from "node:assert/strict";
import {openBrowser} from "./explorer_browser.mjs";
const [port="9231", url="http://127.0.0.1:8773/", directory="/tmp/r0-explorer126-random-evidence"] = process.argv.slice(2);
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
  await waitFor("document.getElementById('family').options.length > 10");
  await choose("training:random");
  assert.equal(await evaluate("document.getElementById('training-settings').open"),false);
  await pointer("#generate"); await waitFor("!busy");
  assert.equal(await evaluate("document.getElementById('status').className"), "", await evaluate("document.getElementById('status').textContent"));
  const first = await evaluate("current.view.episode_id");
  await screenshot("random-dataset.png");
  await pointer("#training-request-download");
  await browser.downloaded("training-request.json");
  await pointer("#generate"); await waitFor("!busy");
  assert.equal(await evaluate("document.getElementById('status').className"), "", await evaluate("document.getElementById('status').textContent"));
  assert.notEqual(await evaluate("current.view.episode_id"),first);
  assert.equal(await evaluate("JSON.parse(current.training_request_json).start"),1);
  await pointer("#saved-data > summary"); await pointer("#open"); await waitFor("!busy");
  assert.equal(await evaluate("document.getElementById('status').className"), "");
  await choose("Linear"); await enter("#rows","32");
  await pointer("#generate"); await waitFor("!busy");
  assert.equal(await evaluate("current.view.total_rows"),32);
  assert.equal(browser.exceptions.length,0);
  console.log("PASS: random training sampler generates fresh draws, exports exact request, reopens saved dataset and returns to manual generation");
} finally {browser.close();}
