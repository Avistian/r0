// Visible pointer/keyboard walkthrough against the running local explorer.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import {openBrowser} from "./explorer_browser.mjs";
const [port="9231", url="http://127.0.0.1:8774/", directory="/tmp/r0-explorer126-tree-evidence"] = process.argv.slice(2);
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
const results = [];
try {
  await waitFor("Object.keys(requestPresets).length > 0");
  const names = await evaluate("Object.keys(requestPresets)");
  for (const name of names) {
    try {
      await choose("request:"+name);
      await pointer("#generate"); await waitFor("!busy",90000);
      const error = await evaluate("document.getElementById('status').className === 'error' ? document.getElementById('status').textContent : null");
      assert.equal(error,null);
      const result = await evaluate("({episode:current.view.episode_id,rows:current.view.total_rows,family:current.view.family,archive:current.archive,classes:current.view.classes})");
      assert.ok(result.rows > 0);
      await screenshot(name+".png");
      results.push({name,status:"PASS",...result});
    } catch (error) {results.push({name,status:"FAIL",error:String(error)});}
    console.log(JSON.stringify(results.at(-1)));
    await fs.writeFile(directory+"/results.json",JSON.stringify(results,null,2));
  }
  assert.equal(browser.exceptions.length,0);
  assert.equal(results.filter(result=>result.status!=="PASS").length,0);
} finally {browser.close();}
