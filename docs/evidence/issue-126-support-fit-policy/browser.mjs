import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import {openBrowser} from '/tmp/r0-support-fit-policy-reference/scripts/explorer_browser.mjs';
const dir='/tmp/r0-support-fit-policy-reference/docs/evidence/issue-126-support-fit-policy';
const b=await openBrowser('9235','http://127.0.0.1:8789/',dir);
const {evaluate:e,send,waitFor,screenshot}=b;
async function key(key,code=key,modifiers=0){for(const type of ['keyDown','keyUp'])await send('Input.dispatchKeyEvent',{type,key,code,modifiers,...(code==='KeyA'?{windowsVirtualKeyCode:65}:{})});}
async function pointer(selector){
 const r=await e(`(()=>{const n=document.querySelector(${JSON.stringify(selector)});n.scrollIntoView({block:'center'});const r=n.getBoundingClientRect();return {x:r.x+r.width/2,y:r.y+r.height/2,visible:n.checkVisibility(),disabled:!!n.disabled};})()`);
 assert.ok(r.visible&&!r.disabled,selector+' must be visible and enabled');
 for(const type of ['mousePressed','mouseReleased'])await send('Input.dispatchMouseEvent',{type,x:r.x,y:r.y,button:'left',clickCount:1});
 await waitFor('!busy');const error=await e(`$('status').className==='error'?$('status').textContent:null`);if(error)throw new Error(error);
}
async function fill(selector,text){await pointer(selector);await key('a','KeyA',2);await send('Input.insertText',{text});await key('Tab');}
async function select(selector,value){
 const index=await e(`Array.from(document.querySelector(${JSON.stringify(selector)}).options).findIndex(o=>o.value===${JSON.stringify(value)})`);assert.ok(index>=0);
 await pointer(selector);await key('Home');for(let i=0;i<index;i++)await key('ArrowDown');await key('Enter');await key('Tab');
 assert.equal(await e(`document.querySelector(${JSON.stringify(selector)}).value`),value);
}
const report={interaction:'Pointer and keyboard; Runtime.evaluate only DOM/state reads and scrollIntoView',exceptions:b.exceptions};
try {
 await pointer('#saved-data > summary');await fill('#archive-path','source.zip');await fill('#saved-id','47');await pointer('#open');
 report.source=await e('current.view.recipe.recipe');
 await pointer('[data-view="compare"]');await pointer('#intervention-load');
 await select('#intervention-node','1');await fill('#intervention-channels','[0]');
 await pointer('#policy-panel > summary');await select('#policy-profile','explicit-typed-policy-r0-v1');await select('#policy-lifecycle','source-reference-population');
 await pointer('#policy-draft');await pointer('#policy-add-location');await pointer('#policy-create');
 const pair=await e('current.intervention');report.afterId=pair.after_id;report.path=pair.path;
 assert.deepEqual(pair.after.recipe.recipe.request.base,report.source);
 assert.deepEqual(pair.after.recipe.recipe.runtime.base,report.source);
 assert.equal(pair.after.recipe.recipe.request.reference_seed,43);
 assert.equal(pair.after.recipe.recipe.request.reference_task_id,47);
 assert.equal(pair.after.recipe.recipe.request.base.fit_seed,37);
 assert.equal(pair.after.recipe.recipe.request.base.fit_task_id,41);
 report.currentQuery={seed:43,task_id:47};report.originalFit={seed:37,task_id:41};
 report.bounds=pair.after.recipe.recipe.bounds;report.retainedFitExact=true;
 await screenshot('saved-policy-comparison.png');
 await fill('#intervention-rows','15,0');await pointer('#intervention-inspect');
 assert.deepEqual(await e('interventionTrace.after.rows'),[15,0]);
 await screenshot('original-row-trace.png');
 await pointer('#intervention-export');await b.downloaded('causal-intervention-pair.zip');
 await fill('#intervention-path',pair.path);await pointer('#intervention-open');assert.equal(await e('current.intervention.after_id'),pair.after_id);
 report.reopened=true;report.downloaded=true;report.status='PASS';assert.equal(b.exceptions.length,0);
} catch(err){report.status='FAIL';report.error=String(err);await screenshot('failure.png');throw err;}
finally {
 const source=report.source;delete report.source;
 if(source){
  for(const key of ['fits','parameter_samples']){await fs.writeFile(`${dir}/retained-source-${key}.json`,JSON.stringify(source[key],null,2));delete source[key];}
  await fs.writeFile(`${dir}/retained-source.json`,JSON.stringify(source,null,2));
 }
 await fs.writeFile(`${dir}/results.json`,JSON.stringify(report,null,2));b.close();
}
