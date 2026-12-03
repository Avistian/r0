import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import {openBrowser} from '/tmp/r0-explorer-row-population-policy-ui/scripts/explorer_browser.mjs';
const dir='/tmp/r0-explorer-row-population-policy-ui/docs/evidence/issue-126-row-policy';
const b=await openBrowser('9235','http://127.0.0.1:8789/',dir);
const {evaluate:e,waitFor,screenshot}=b;
async function click(id){
 await e(`(()=>{let n=$('${id}').parentElement;while(n){if(n.tagName==='DETAILS')n.open=true;n=n.parentElement;}})()`);
 const pos=await e(`(()=>{const n=$('${id}');n.scrollIntoView({block:'center'});const r=n.getBoundingClientRect();return {x:r.x+r.width/2,y:r.y+r.height/2,visible:n.checkVisibility()};})()`);
 assert.ok(pos.visible,id+' visible');
 for(const type of ['mousePressed','mouseReleased'])await b.send('Input.dispatchMouseEvent',{type,x:pos.x,y:pos.y,button:'left',clickCount:1});
 await waitFor('!busy');const error=await e(`$('status').className==='error'?$('status').textContent:null`);if(error)throw new Error(error);
}
const report={cases:[],exceptions:b.exceptions};
try {
 for(const [name,id] of [['plain',41],['query',83]]) {
  await e(`$('archive-path').value='${name}.zip';$('saved-id').value='${id}';`);await click('open');
  assert.equal(await e(`$('policy-profile').value`),'explicit-typed-policy-r0-v1');
  assert.equal(await e(`$('policy-lifecycle').value`),'source-reference-population');
  assert.equal(await e(`Array.from($('policy-lifecycle').options).find(o=>o.value==='independent-calibration-r0').disabled`),true);
  await e(`document.querySelector('[data-view=compare]').click()`);await click('intervention-load');await click('policy-draft');
  await e(`$('intervention-node').value='1';$('intervention-channels').value='[0]';`);
  await click('policy-add-location');
  await click('policy-create');
  const pair=await e('current.intervention');
  assert.equal(pair.after.recipe.recipe.version,'sampled-row-population-policy-r0-v1');
  assert.equal(pair.after.recipe.recipe.bounds[0].minimum.length,1);
  await e(`$('policy-panel').open=true;`);await screenshot(`${name}-comparison.png`);
  await click('intervention-export');await waitFor(`!busy`);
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
