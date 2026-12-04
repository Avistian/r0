import fs from 'node:fs/promises';
import {openBrowser} from '/tmp/r0-explorer126-integrated-final/scripts/explorer_browser.mjs';
const dir='/tmp/r0-integrated-1f5c3e0b-qualification/batch';
const b=await openBrowser(9253,'http://127.0.0.1:8797/',dir);
const fixture=JSON.parse(await fs.readFile('/tmp/r0-integrated-1f5c3e0b-qualification/batch-fixture.json','utf8'));
async function point(selector){
  const box=await b.evaluate(`(()=>{const e=document.querySelector(${JSON.stringify(selector)});if(!e)throw new Error('Missing selector');e.scrollIntoView({block:'center'});const r=e.getBoundingClientRect();return {x:r.x+r.width/2,y:r.y+r.height/2};})()`);
  await b.send('Input.dispatchMouseEvent',{type:'mousePressed',button:'left',clickCount:1,...box});
  await b.send('Input.dispatchMouseEvent',{type:'mouseReleased',button:'left',clickCount:1,...box});
}
async function reveal(id){
  while(await b.evaluate(`!!document.getElementById(${JSON.stringify(id)}).closest('details:not([open])')`)){
    const box=await b.evaluate(`(()=>{const e=document.getElementById(${JSON.stringify(id)}).closest('details:not([open])').querySelector('summary');e.scrollIntoView({block:'center'});const r=e.getBoundingClientRect();return {x:r.x+r.width/2,y:r.y+r.height/2};})()`);
    await b.send('Input.dispatchMouseEvent',{type:'mousePressed',button:'left',clickCount:1,...box});await b.send('Input.dispatchMouseEvent',{type:'mouseReleased',button:'left',clickCount:1,...box});
  }
}
async function click(id){await reveal(id);await point('#'+id);await b.waitFor('!busy');const error=await b.evaluate(`$('status').className==='error'?$('status').textContent:null`);if(error)throw new Error(error);}
async function fill(id,value){await reveal(id);await point('#'+id);await b.send('Input.dispatchKeyEvent',{type:'keyDown',key:'a',code:'KeyA',windowsVirtualKeyCode:65,modifiers:2});await b.send('Input.dispatchKeyEvent',{type:'keyUp',key:'a',code:'KeyA',windowsVirtualKeyCode:65,modifiers:2});await b.send('Input.insertText',{text:String(value)});}
await fill('archive-path',fixture.archive);await fill('saved-id','41');await click('open');
await point('[data-view="compare"]');
if(await b.evaluate(`$('batch-policy-panel').hidden || !$('next').disabled`))throw new Error('Missing panel or Next restriction');
await click('batch-add-change');await click('batch-create');
const hard=await b.evaluate('current.intervention');
await click('batch-add-address');await fill('batch-selection-seed','9007199254740997');await fill('batch-value-seed','9007199254740999');await click('batch-sample');
const sampled=await b.evaluate('({path:current.intervention.path,after_id:current.intervention.after_id,card:current.intervention.card,recipe:current.intervention.after.recipe.recipe})');
await click('intervention-export');
await b.screenshot('sampled-policy.png');
await click('batch-open-result');
const opened=await b.evaluate('current.view.episode_id');await click('generate');
if(await b.evaluate('current.view.episode_id')!==opened)throw new Error('Replay changed identity');
if(!await b.evaluate(`$('next').disabled && $('batch-policy-editors').hidden`))throw new Error('Result allowed Next or nested edit');
await fill('archive-path',fixture.archive);await fill('saved-id','41');await click('open');
await point('[data-view="compare"]');
await point('#batch-node');await b.send('Input.dispatchKeyEvent',{type:'keyDown',key:'ArrowDown',windowsVirtualKeyCode:40});await b.send('Input.dispatchKeyEvent',{type:'keyDown',key:'Enter',windowsVirtualKeyCode:13});await b.send('Input.dispatchKeyEvent',{type:'keyDown',key:'Tab',windowsVirtualKeyCode:9});
await click('batch-load-function');
const functionRecord=JSON.parse(await b.evaluate(`$('batch-function').value`));
functionRecord.matrix=functionRecord.matrix.map(row=>row.map(value=>value*2));
await fill('batch-function',JSON.stringify(functionRecord));await click('batch-add-function');await click('batch-create');
const soft=await b.evaluate('({path:current.intervention.path,card:current.intervention.card})');
await b.screenshot('soft-change.png');
async function selectFamily(value){
  const index=await b.evaluate(`[...$('family').options].findIndex(o=>o.value===${JSON.stringify(value)})`);
  if(index<0)throw new Error('Missing family '+value);
  await point('#family');
  await b.send('Input.dispatchKeyEvent',{type:'keyDown',key:'Home',windowsVirtualKeyCode:36});
  for(let i=0;i<index;i++)await b.send('Input.dispatchKeyEvent',{type:'keyDown',key:'ArrowDown',windowsVirtualKeyCode:40});
  await b.send('Input.dispatchKeyEvent',{type:'keyDown',key:'Enter',windowsVirtualKeyCode:13});
  await b.send('Input.dispatchKeyEvent',{type:'keyDown',key:'Tab',windowsVirtualKeyCode:9});
}
await selectFamily('Linear');
if(await b.evaluate(`$('next').disabled`))throw new Error('Batch restriction stuck on Linear');
await selectFamily('retained-batch');
if(!await b.evaluate(`$('next').disabled && JSON.parse($('recipe').value).version==='actual-batch-graph-recipe-v1'`))throw new Error('Returning to batch lost original archive');
await selectFamily('Linear');await click('generate');
if(await b.evaluate('current.view.family')!=='linear')throw new Error('Linear generation intercepted');
await fs.writeFile(dir+'/results.json',JSON.stringify({status:'PASS',hard_path:hard.path,hard_card:hard.card,sampled_path:sampled.path,sampled_after:sampled.after_id,selected:sampled.recipe.selected,bounds:sampled.recipe.bounds,soft,exceptions:b.exceptions},null,2));
await fs.writeFile(dir+'/sampled-receipt.json',JSON.stringify({initial:sampled.recipe.initial,final:sampled.recipe.final,raw:sampled.recipe.raw},null,2));
b.close();
