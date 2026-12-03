// Visible pointer/keyboard walkthrough against the running local explorer.
import assert from "node:assert/strict";
import {openBrowser} from "./explorer_browser.mjs";
const [port="9231", url="http://127.0.0.1:8771/", directory="/tmp/r0-explorer126-evidence"] = process.argv.slice(2);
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
try {
  assert.equal(await evaluate("document.getElementById('manual-settings').open"),false);
  await screenshot("01-start.png");
  await enter("#rows","32");
  assert.equal(await evaluate("Number(document.getElementById('context').value)"),24);
  await enter("#features","2");
  await pointer("#generate");
  await waitFor("!busy && current !== null");
  assert.equal(await evaluate("current.view.total_rows"),32);
  assert.equal(await evaluate("current.view.features.length"),2);
  await screenshot("02-dataset.png");
  await pointer('[data-view="mechanism"]');
  assert.ok(await evaluate("document.getElementById('graph').checkVisibility()"));
  await pointer('[data-view="compare"]');
  assert.ok(await evaluate("document.getElementById('pair-create').checkVisibility()"));
  await pointer("#pair-create"); await waitFor("!busy");
  assert.ok(await evaluate("Boolean(current.pair)"));
  await screenshot("03-comparison.png");
  await pointer('[data-view="data"]');
  await pointer("#family"); await key("ArrowDown"); await key("Enter"); await key("Tab");
  await waitFor("!busy");
  await pointer("#family"); await key("ArrowUp"); await key("Enter"); await key("Tab");
  await waitFor("!busy");
  assert.equal(await evaluate("Number(document.getElementById('rows').value)"),32);
  await pointer("#export"); await waitFor("!busy");
  assert.equal(await evaluate("document.getElementById('status').className"),"");
  assert.ok(browser.downloads.length > 0);
  await browser.downloaded(browser.downloads.at(-1).suggestedFilename);
  const identity = await evaluate("current.view.episode_id");
  await pointer("#saved-data > summary");
  await pointer("#open"); await waitFor("!busy");
  assert.equal(await evaluate("current.view.episode_id"),identity);
  await screenshot("04-reopened.png");
  await enter("#rows","48");
  await pointer("#open"); await waitFor("!busy");
  assert.equal(await evaluate("Number(document.getElementById('rows').value)"),32);
  await pointer("#family"); await key("ArrowDown"); await key("Enter"); await key("Tab");
  await waitFor("!busy");
  await pointer("#family"); await key("ArrowUp"); await key("Enter"); await key("Tab");
  await waitFor("!busy");
  assert.equal(await evaluate("Number(document.getElementById('rows').value)"),48);
  assert.equal(browser.exceptions.length,0);
  console.log("PASS: visible generation, shape defaults, exploration navigation, family draft restoration, comparison, download and saved reopen");
} finally {browser.close();}
