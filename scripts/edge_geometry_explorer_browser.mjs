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
const results={status:"RUNNING",url,cases:[]};
try {
  await waitFor("Object.keys(constructionExamples).length>0");
  await choose("#family","construction:Explicit causal graph");await action("#generate");
  await action('[data-view="compare"]');await action("#mechanism-load");
  await choose("#mechanism-node","2");
  let info=JSON.parse(await evaluate("document.getElementById('mechanism-node-info').textContent"));
  assert.deepEqual(info.channel_geometry.parent_input_spans,[{node:0,start:0,stop:2,width:2},{node:1,start:2,stop:4,width:2}]);
  assert.match(await evaluate("document.getElementById('causal-structure').textContent"),/input \[2,4\)/);
  results.cases.push("functional ordered parent spans 0:2,2:4");
  await enter("#mechanism-parents","[0]");await action("#mechanism-apply");
  await choose("#mechanism-node","1");await choose("#mechanism-node","2");
  info=JSON.parse(await evaluate("document.getElementById('mechanism-node-info').textContent"));
  assert.equal(info.channel_geometry.status,"unvalidated-draft");assert.equal(info.channel_geometry.parent_input_spans,undefined);
  await choose("#family","construction:Native mixed graph (authored)");await action("#generate");
  await action("#mechanism-load");await choose("#mechanism-node","3");
  info=JSON.parse(await evaluate("document.getElementById('mechanism-node-info').textContent"));
  assert.deepEqual(info.channel_geometry.parent_input_spans,[{node:2,start:0,stop:3,width:3}]);
  assert.equal(info.channel_geometry.value_width,1);assert.equal(info.channel_geometry.encoded_width,3);
  await screenshot("native-encoded-edge.png");results.cases.push("native categorical value1 encoded3");
  await choose("#family","construction:Native heterogeneous vector graph");await action("#generate");
  await action("#mechanism-load");await choose("#mechanism-node","1");
  info=JSON.parse(await evaluate("document.getElementById('mechanism-node-info').textContent"));
  assert.deepEqual(info.channel_geometry.parent_input_spans,[{node:0,start:0,stop:6,width:6}]);
  assert.equal(info.channel_geometry.value_width,3);assert.equal(info.channel_geometry.encoded_width,8);
  results.cases.push("heterogeneous vector parent encoding6 output encoding8");
  await choose("#family","construction:Standalone network: sparse + gated + skip (authored)");await action("#generate");
  await action("#mechanism-load");await choose("#network-block","1");
  info=JSON.parse(await evaluate("document.getElementById('network-block-info').textContent"));
  assert.deepEqual(info.channel_geometry.parent_input_spans,[{state:0,start:0,stop:2,width:2},{state:1,start:2,stop:4,width:2}]);
  await choose("#network-block","0");
  info=JSON.parse(await evaluate("document.getElementById('network-block-info').textContent"));
  assert.deepEqual(info.channel_geometry.projected_skips,[{state:0,input_width:2,output_width:2}]);
  await screenshot("network-dimensional-edges.png");results.cases.push("network concatenation and projected skips");
  assert.equal(browser.exceptions.length,0);results.status="PASS";
} catch(error){results.status="FAIL";results.error=String(error);throw error;}
finally{await fs.writeFile(path.join(directory,"results.json"),JSON.stringify(results,null,2));browser.close();}
