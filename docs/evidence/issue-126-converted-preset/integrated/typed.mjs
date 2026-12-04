import fs from 'node:fs/promises';
import {openBrowser} from '/tmp/r0-explorer126-integrated-final/scripts/explorer_browser.mjs';
const dir='/tmp/r0-integrated-1f5c3e0b-qualification/typed';
const b=await openBrowser(9253,'http://127.0.0.1:8797/',dir);
const fixtures=JSON.parse(await fs.readFile('/tmp/r0-integrated-1f5c3e0b-qualification/typed-fixtures.json','utf8'));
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


const rows=[];
for(const fixture of fixtures){
 await fill('archive-path',fixture.archive);await fill('saved-id',fixture.task_id);await click('open');
 await reveal('classes');
 const actual=await b.evaluate(`({type:$('task-type').value,classes:Number($('classes').value),visible:$('task-type').getBoundingClientRect().height>0,disabled:$('task-type').disabled,classesVisible:$('classes').getBoundingClientRect().height>0})`);
 rows.push({expected:fixture,actual});
 if(actual.type!==fixture.task_type || actual.classes!==fixture.classes || !actual.visible || !actual.classesVisible){await fs.writeFile(dir+'/red.json',JSON.stringify({status:'REJECT',rows},null,2));b.close();throw new Error('Typed sidebar differs from backend task semantics');}
 await b.screenshot(fixture.task_type+'.png');
}
await fs.writeFile(dir+'/green.json',JSON.stringify({status:'PASS',rows,exceptions:b.exceptions},null,2));b.close();
