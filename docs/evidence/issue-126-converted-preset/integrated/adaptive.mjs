import fs from 'node:fs/promises';
import {openBrowser} from '/tmp/r0-explorer126-integrated-final/scripts/explorer_browser.mjs';
const dir='/tmp/r0-integrated-1f5c3e0b-qualification/adaptive';
const b=await openBrowser(9253,'http://127.0.0.1:8797/',dir);
const fixture=JSON.parse(await fs.readFile('/tmp/r0-integrated-1f5c3e0b-qualification/adaptive-fixture.json','utf8'));
async function point(selector){
  const box=await b.evaluate(`(()=>{const e=document.querySelector(${JSON.stringify(selector)});if(!e)throw new Error('Missing selector');e.scrollIntoView({block:'center'});const r=e.getBoundingClientRect();return {x:r.x+r.width/2,y:r.y+r.height/2};})()`);
  await b.send('Input.dispatchMouseEvent',{type:'mousePressed',button:'left',clickCount:1,...box});
  await b.send('Input.dispatchMouseEvent',{type:'mouseReleased',button:'left',clickCount:1,...box});
}
async function reveal(id){
  while(await b.evaluate(`!!document.getElementById(${JSON.stringify(id)}).closest('details:not([open])')`)){
    const box=await b.evaluate(`(()=>{let d=document.getElementById(${JSON.stringify(id)}).closest('details:not([open])');while(d.parentElement.closest('details:not([open])'))d=d.parentElement.closest('details:not([open])');const e=d.querySelector('summary');e.scrollIntoView({block:'center'});const r=e.getBoundingClientRect();return {x:r.x+r.width/2,y:r.y+r.height/2};})()`);
    await b.send('Input.dispatchMouseEvent',{type:'mousePressed',button:'left',clickCount:1,...box});await b.send('Input.dispatchMouseEvent',{type:'mouseReleased',button:'left',clickCount:1,...box});
  }
}
async function click(id){await reveal(id);await point('#'+id);await b.waitFor('!busy');const error=await b.evaluate(`$('status').className==='error'?$('status').textContent:null`);if(error)throw new Error(error);}
async function fill(id,value){await reveal(id);await point('#'+id);await b.send('Input.dispatchKeyEvent',{type:'keyDown',key:'a',code:'KeyA',windowsVirtualKeyCode:65,modifiers:2});await b.send('Input.dispatchKeyEvent',{type:'keyUp',key:'a',code:'KeyA',windowsVirtualKeyCode:65,modifiers:2});await b.send('Input.insertText',{text:String(value)});}

await fill('archive-path',fixture.archive);await fill('saved-id',fixture.task_id);await click('open');
const active=await b.evaluate('current.view.episode_id');
await fill('mixture-adaptive-state',fixture.literal);await click('mixture-adaptive-run');
if(!await b.evaluate(`$('mixture-adaptive-notice').textContent.startsWith('Arithmetic only')`))throw new Error('Unverified counters mislabelled');
const literal=JSON.parse(await b.evaluate('mixtureAdaptiveJSON'));
if(literal.probabilities[1].join(',')!=='3/5,2/5')throw new Error('Wrong literal probabilities');
await b.screenshot('arithmetic-history.png');
await click('mixture-adaptive-download');await b.downloaded('adaptive-policy-history.json');
await fs.rename(dir+'/adaptive-policy-history.json',dir+'/arithmetic-history.json');
await fill('mixture-adaptive-state',fixture.verified);await fill('mixture-adaptive-paths','["round0"]');await click('mixture-adaptive-run');
if(!await b.evaluate(`$('mixture-adaptive-notice').textContent.startsWith('Verified sealed sources')`))throw new Error('Source verification absent');
const verified=JSON.parse(await b.evaluate('mixtureAdaptiveJSON'));
await b.screenshot('verified-history.png');
await click('mixture-adaptive-download');await b.downloaded('adaptive-policy-history.json',2);
await fs.rename(dir+'/adaptive-policy-history.json',dir+'/verified-history.json');
await fill('mixture-adaptive-paths','["../escape"]');await point('#mixture-adaptive-run');await b.waitFor('!busy');
const refusal=await b.evaluate(`$('status').textContent`);
if(!refusal.includes('inside'))throw new Error('Path escape accepted');
if(await b.evaluate('mixtureAdaptiveJSON')!==null)throw new Error('Stale download retained after failure');
if(await b.evaluate('current.view.episode_id')!==active)throw new Error('Active dataset changed');
await fs.writeFile(dir+'/browser.json',JSON.stringify({status:'PASS',active_episode:active,arithmetic_state:literal.state_id,verified_state:verified.state_id,refusal,exceptions:b.exceptions,downloads:b.downloads},null,2));
b.close();
