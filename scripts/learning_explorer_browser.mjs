// Visible pointer/keyboard walkthrough against the running local explorer.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import {openBrowser} from "./explorer_browser.mjs";
const [port="9231", url="http://127.0.0.1:8785/", directory="/tmp/r0-explorer126-learning-evidence"] = process.argv.slice(2);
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
  await pointer("#generate"); await waitFor("!busy");
  await pointer('[data-view="mechanism"]');
  await pointer("#learning-examples > summary");
  const cases = [["0.25","0.5",-2,-2],["0.25","0.51",-2,-1],["0.26","0.5",3,3],["0.25000000000000006","0.5",3,3]];
  for (const [x0,x1,stump,depth] of cases) {
    await enter("#learn-x0",x0); await enter("#learn-x1",x1); await pointer("#learn-route");
    const result = await evaluate("document.getElementById('learn-route-result').textContent");
    assert.ok(result.includes(`stump = ${stump}; depth-two = ${depth}.`), result);
  }
  await enter("#learn-x0", ""); await pointer("#learn-route");
  assert.equal(await evaluate("document.getElementById('learn-route-result').textContent"), "Enter two finite example values.");
  await enter("#learn-x0","0.25"); await pointer("#learn-route");
  await screenshot("worked-tree.png");
  const exercises = await evaluate("document.querySelectorAll('#learning-examples article details').length");
  assert.equal(exercises,3);
  await pointer("#learning-examples article:last-of-type details summary");
  await screenshot("counting-exercise.png");
  assert.deepEqual(browser.exceptions,[]);
  await fs.writeFile(directory+"/results.json",JSON.stringify({cases,exercises,exceptions:browser.exceptions},null,2)+"\n");
  console.log("PASS: visible worked examples, equality routing and finite-input validation");
} finally { await browser.close(); }
