import fs from 'node:fs/promises';
import {openBrowser} from '../../../scripts/explorer_browser.mjs';
const dir='docs/evidence/issue-126-rejection-cohort';
const b=await openBrowser(9235,'http://127.0.0.1:8789/',dir);
const fixture=JSON.parse(await fs.readFile('/tmp/r0-rejection-cohort-fixture.json','utf8'));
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


await fill('archive-path',fixture.entries[0].archive);await fill('saved-id',fixture.entries[0].task_id);await click('open');
const active=await b.evaluate('current.view.episode_id');
await point('[data-view="mechanism"]');
await fill('rejection-request',fixture.request);
await fill('rejection-cohort-addresses',JSON.stringify([...fixture.entries,{archive:'missing.zip',task_id:'0'}]));
await click('rejection-cohort-load');
const report=JSON.parse(await b.evaluate('rejectionCohortJSON'));
if(report.tasks.inspected!==2||report.tasks.unavailable!==1||report.tasks.exhausted!==2||report.attempts.rejected!==4)throw new Error('Incorrect task or attempt denominator');
const first=await b.evaluate('rejectionView.episode_id');
await point('#rejection-cohort-selected');await b.send('Input.dispatchKeyEvent',{type:'keyDown',key:'ArrowDown',windowsVirtualKeyCode:40});await b.send('Input.dispatchKeyEvent',{type:'keyDown',key:'Enter',windowsVirtualKeyCode:13});await b.send('Input.dispatchKeyEvent',{type:'keyDown',key:'Tab',windowsVirtualKeyCode:9});
const selected=await b.evaluate('rejectionView.episode_id');
if(selected===first)throw new Error('Selected task charts did not change');
await b.screenshot('cohort.png');
await click('rejection-cohort-download');await b.downloaded('rejection-cohort.json');
await fill('rejection-cohort-addresses','[{"archive":"../escape.zip","task_id":"0"}]');await point('#rejection-cohort-load');await b.waitFor('!busy');
const refusal=await b.evaluate(`$('status').textContent`);
if(!refusal.includes('inside'))throw new Error('Path escape accepted');
if(await b.evaluate('rejectionCohortJSON')!==null)throw new Error('Stale cohort download retained');
if(!await b.evaluate(`$('rejection-download').disabled`))throw new Error('Unavailable diagnostic download enabled');
if(await b.evaluate('current.view.episode_id')!==active)throw new Error('Active dataset changed');
await fs.writeFile(dir+'/browser.json',JSON.stringify({status:'PASS',active_episode:active,first_report:first,selected_report:selected,tasks:report.tasks,attempts:report.attempts,rows:report.rows,refusal,exceptions:b.exceptions,downloads:b.downloads},null,2));
b.close();
