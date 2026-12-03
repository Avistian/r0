// Genuine saved/online fixture, then pointer/keyboard UI actions on a local server.
// Arguments: CDP port, explorer URL, evidence directory, server output directory.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import path from "node:path";
import {createHash} from "node:crypto";
import {execFileSync} from "node:child_process";
import {openBrowser} from "./explorer_browser.mjs";

const [port="9234", url="http://127.0.0.1:8788/", directory="/tmp/r0-mixture-browser-evidence", output="/tmp/r0-mixture-browser-data"] = process.argv.slice(2);
const fixtureSource = `
import json, sys
from dataclasses import replace
from pathlib import Path
from r0.modules import generation as g, priors as p
root = Path(sys.argv[1])
campaign = root / "mixture-campaign"
if campaign.exists():
    raise ValueError("Use a fresh output directory for this walkthrough")
request = g.RunRequest(p.LinearRecipe(rows=32,context_rows=16,features=2,signal_features=2,active_features=2),seed=7,count=1,max_seconds=30,max_bytes=8000000)
plan = g.CoveragePlan((g.CoverageStratum("a",request),g.CoverageStratum("b",replace(request,seed=8))),total=6,shard_size=1,require_fresh=False)
for index in (0,3):
    result=g.run_coverage_shard(plan,index,campaign)
    assert result.returncode == 0, result.stderr
with g.OnlineCoverageStream(plan,rank=1,world_size=2) as stream:
    first=next(stream)
    stream.acknowledge(first.task_id,used_for_training=False)
    second=next(stream)
    stream.acknowledge(second.task_id,used_for_training=True)
    checkpoint=stream.state_dict()
print(json.dumps({"plan_json":plan.to_json(),"checkpoint":checkpoint,"saved_report":g.inspect_coverage(plan,campaign)}))
`;
const fixture = JSON.parse(execFileSync("python3", ["scripts/run_check.py","python","-c",fixtureSource,output], {encoding:"utf8",env:process.env}));
await fs.mkdir(directory,{recursive:true});
await fs.writeFile(path.join(directory,"fixture.json"),JSON.stringify(fixture,null,2));
async function snapshot(root) {
  const result = {};
  async function visit(folder) {
    for (const entry of await fs.readdir(folder,{withFileTypes:true})) {
      const file=path.join(folder,entry.name);
      if (entry.isDirectory()) await visit(file);
      else if (entry.isFile()) result[path.relative(root,file)]={sha256:createHash("sha256").update(await fs.readFile(file)).digest("hex"),mtimeMs:(await fs.stat(file)).mtimeMs};
    }
  }
  await visit(root); return result;
}
const before = await snapshot(output);
const browser = await openBrowser(port,url,directory);
const {evaluate,send,waitFor,screenshot}=browser;
async function pointer(selector) {
  const point=await evaluate(`(() => {const e=document.querySelector(${JSON.stringify(selector)});e.scrollIntoView({block:'center'});const r=e.getBoundingClientRect();return {x:r.x+r.width/2,y:r.y+r.height/2,visible:e.checkVisibility()};})()`);
  assert.ok(point.visible,selector);
  for (const type of ["mousePressed","mouseReleased"]) await send("Input.dispatchMouseEvent",{type,x:point.x,y:point.y,button:"left",clickCount:1});
}
async function enter(selector,text) {
  await pointer(selector);
  for (const type of ["keyDown","keyUp"]) await send("Input.dispatchKeyEvent",{type,key:"a",code:"KeyA",windowsVirtualKeyCode:65,modifiers:2});
  await send("Input.insertText",{text});
  for (const type of ["keyDown","keyUp"]) await send("Input.dispatchKeyEvent",{type,key:"Tab",code:"Tab"});
}
try {
  assert.equal(await evaluate("current"),null);
  await pointer("#mixture-view > summary");
  await enter("#mixture-view-plan",fixture.plan_json);
  await enter("#mixture-view-path","mixture-campaign");
  await enter("#mixture-view-checkpoint",JSON.stringify(fixture.checkpoint));
  await pointer("#mixture-view-load"); await waitFor("!busy");
  assert.equal(await evaluate("document.getElementById('status').className"),"",await evaluate("document.getElementById('status').textContent"));
  const view=await evaluate("JSON.parse(mixtureViewJSON)");
  assert.deepEqual(view.saved_campaign.report,fixture.saved_report);
  assert.deepEqual(view.online_checkpoint.checkpoint,fixture.checkpoint);
  assert.equal(view.saved_campaign.counts.committed.count,2);
  assert.equal(view.saved_campaign.counts.committed.denominator,6);
  assert.equal(view.saved_campaign.counts.pending.count,4);
  assert.equal(view.saved_campaign.counts.unassessed.count,2);
  assert.equal(view.saved_campaign.counts.accepted_by_source.count,0);
  assert.equal(view.online_checkpoint.acknowledged.count,2);
  assert.equal(view.online_checkpoint.acknowledged.denominator,3);
  assert.equal(view.online_checkpoint.scheduled_prefix.count,4);
  assert.equal(view.online_checkpoint.counts.checkpoint_recorded_consumed.count,1);
  assert.equal(view.online_checkpoint.counts.checkpoint_recorded_consumed.denominator,2);
  assert.equal(view.queued.count,null); assert.equal(view.cache.count,null);
  assert.match(await evaluate("document.getElementById('mixture-view-saved').innerText"),/Committed artifacts/);
  await evaluate("document.getElementById('mixture-view-saved-note').scrollIntoView({block:'start'})");
  await screenshot("saved-and-checkpoint-accounting.png");
  await pointer("#mixture-view-download");
  await browser.downloaded("mixture-accounting.json");
  assert.deepEqual(JSON.parse(await fs.readFile(path.join(directory,"mixture-accounting.json"),"utf8")),view);
  assert.equal(await evaluate("current"),null);
  await enter("#mixture-view-path","../outside");
  await pointer("#mixture-view-load"); await waitFor("!busy");
  assert.equal(await evaluate("document.getElementById('status').className"),"error");
  assert.match(await evaluate("document.getElementById('status').textContent"),/inside/);
  assert.equal(await evaluate("document.getElementById('mixture-view-content').hidden"),true);
  await evaluate("document.getElementById('status').scrollIntoView({block:'start'})");
  await screenshot("path-refusal.png");
  assert.deepEqual(await snapshot(output),before);
  assert.equal(browser.exceptions.length,0);
  const results={status:"PASS",url,active_dataset:null,plan_id:view.plan_id,saved_committed:2,saved_requested:6,saved_pending:4,source_accepted:0,source_unassessed:2,rank:1,world_size:2,rank_acknowledged:2,rank_planned:3,global_prefix:4,checkpoint_recorded_consumed:1,consumption_denominator:2,queued:null,cache:null,download_matches:true,path_escape_refused:true,artifact_hashes_and_mtimes_unchanged:true,checkpoint_unchanged:true,browser_exceptions:browser.exceptions.length};
  await fs.writeFile(path.join(directory,"results.json"),JSON.stringify(results,null,2));
  await fs.writeFile(path.join(directory,"artifact-snapshot.json"),JSON.stringify(before,null,2));
  console.log(JSON.stringify(results));
} finally {browser.close();}
