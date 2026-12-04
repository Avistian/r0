import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import {openBrowser} from '../../../../scripts/explorer_browser.mjs';
const [port='9249',url='http://127.0.0.1:8794/',dir='/tmp/r0-integrated-962-row-browser']=process.argv.slice(2);
const b=await openBrowser(port,url,dir);
const {evaluate:e,waitFor,screenshot}=b;
async function pointer(selector) {
 const pos=await e(`(()=>{const n=document.querySelector(${JSON.stringify(selector)});n.scrollIntoView({block:'center'});const r=n.getBoundingClientRect();return {x:r.x+r.width/2,y:r.y+r.height/2,visible:n.checkVisibility()};})()`);
 assert.ok(pos.visible,selector+' visible');
 for(const type of ['mousePressed','mouseReleased'])await b.send('Input.dispatchMouseEvent',{type,x:pos.x,y:pos.y,button:'left',clickCount:1});
}
async function reveal(id) {
 for(let i=0;i<20;i++) {
  const selector=await e(`(()=>{let n=$('${id}').parentElement,last=null;while(n){if(n.tagName==='DETAILS'&&!n.open)last=n;n=n.parentElement;}if(!last)return null;return 'details:nth-of-type('+([].indexOf.call(last.parentElement.children,last)+1)+')';})()`);
  if(selector===null)return;
  const pos=await e(`(()=>{let n=$('${id}').parentElement,last=null;while(n){if(n.tagName==='DETAILS'&&!n.open)last=n;n=n.parentElement;}const h=last.querySelector(':scope > summary');h.scrollIntoView({block:'center'});const r=h.getBoundingClientRect();return {x:r.x+r.width/2,y:r.y+r.height/2,visible:h.checkVisibility()};})()`);
  assert.ok(pos.visible,'details summary visible');
  for(const type of ['mousePressed','mouseReleased'])await b.send('Input.dispatchMouseEvent',{type,x:pos.x,y:pos.y,button:'left',clickCount:1});
 }
 throw new Error('details depth exceeded');
}
async function key(key,code=key){for(const type of ['keyDown','keyUp'])await b.send('Input.dispatchKeyEvent',{type,key,code});}
async function fill(id,text){await reveal(id);await pointer('#'+id);for(const type of ['keyDown','keyUp'])await b.send('Input.dispatchKeyEvent',{type,key:'a',code:'KeyA',windowsVirtualKeyCode:65,modifiers:2});await b.send('Input.insertText',{text});await key('Tab');}
async function select(id,value){await reveal(id);const index=await e(`Array.from($('${id}').options).findIndex(o=>o.value===${JSON.stringify(value)})`);assert.ok(index>=0);await pointer('#'+id);await key('Home');for(let i=0;i<index;i++)await key('ArrowDown');await key('Enter');await key('Tab');}
async function click(id){
 await reveal(id);await pointer('#'+id);
 await waitFor('!busy',120000);const error=await e(`$('status').className==='error'?$('status').textContent:null`);if(error)throw new Error(error);
}
const report={cases:[],exceptions:b.exceptions};
try {
 for(const [name,id] of [['plain',41],['query',83]]) {
  await fill('archive-path',name+'.zip');await fill('saved-id',String(id));await click('open');
  assert.equal(await e(`$('policy-profile').value`),'explicit-typed-policy-r0-v1');
  assert.equal(await e(`$('policy-lifecycle').value`),'source-reference-population');
  assert.equal(await e(`Array.from($('policy-lifecycle').options).find(o=>o.value==='independent-calibration-r0').disabled`),true);
  await pointer('[data-view=compare]');await click('intervention-load');await click('policy-draft');
  await select('intervention-node','1');await fill('intervention-channels','[0]');
  await click('policy-add-location');
  await click('policy-create');
  const pair=await e('current.intervention');
  assert.equal(pair.after.recipe.recipe.version,'sampled-row-population-policy-r0-v1');
  assert.equal(pair.after.recipe.recipe.bounds[0].minimum.length,1);
  await reveal('policy-draft');await screenshot(`${name}-comparison.png`);
  await click('intervention-export');await b.downloaded('causal-intervention-pair.zip',report.cases.length+1);
  await click('policy-activate');
  const original=await e('current.view.episode_id');
  assert.equal(await e(`$('next').disabled`),true);
  await click('generate');assert.equal(await e('current.view.episode_id'),original);
  await screenshot(`${name}-active.png`);
  report.cases.push({name,source:pair.before_id,after:pair.after_id,path:pair.path,receipt:pair.after.recipe.recipe.bounds,sourceFingerprint:pair.after.recipe.recipe.source_fingerprint,replayExact:true,nextDisabled:true});
 }
 assert.equal(b.exceptions.length,0);report.status='PASS';
} catch(err){report.status='FAIL';report.error=String(err);await screenshot('failure.png');throw err;}
finally {await fs.writeFile(`${dir}/results.json`,JSON.stringify(report,null,2));b.close();}
