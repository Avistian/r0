// Run against an isolated explorer and Chromium with remote debugging enabled.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import {openBrowser} from "./explorer_browser.mjs";

const output = process.argv[2] || "/tmp/r0-family-browser-evidence";
const browser = await openBrowser(9247, "http://127.0.0.1:8766/", output);
const results = [];
try {
  await browser.waitFor("datasetFamiliesInitialized && !busy");
  const cases = [
    ["construction:Explicit causal graph", "binary", 3],
    ["construction:Geometry-sampled causal graph", "multiclass", 6],
    ["family:network/dense", "regression", 4],
    ["family:fitted-tree/dt", "multiclass", 3],
    ["family:tree/direct-forest", "binary", 3],
  ];
  for (const [family, task, width] of cases) {
    await browser.evaluate(`$("family").value=${JSON.stringify(family)}; $("family").onchange();`);
    await browser.waitFor("!busy");
    assert.equal(await browser.evaluate("isDatasetFamily()"), true);
    assert.equal(await browser.evaluate('$("features").disabled || $("task-type").disabled'), false);
    await browser.evaluate(`
      $("rows").value=16; $("rows").onchange();
      $("context").value=8; $("context").onchange();
      $("features").value=${width}; $("features").onchange();
      $("task-type").value=${JSON.stringify(task)}; $("task-type").onchange();
    `);
    await browser.click("generate");
    const result = await browser.evaluate('({family:$("family").value,type:current.view.task_type,features:current.view.features.length,recipe:current.recipe_json})');
    assert.equal(result.type, task); assert.equal(result.features, width);
    await browser.evaluate('document.querySelector("[data-view=mechanism]").click()');
    await browser.waitFor("!busy");
    assert.ok(await browser.evaluate("generationGraph?.nodes.length > 0"));
    await browser.screenshot(`family-${results.length}.png`);
    results.push({family,task,width,graphNodes:await browser.evaluate("generationGraph.nodes.length")});
    if (family.includes("Explicit")) {
      await browser.click("replay");
      assert.deepEqual(JSON.parse(await browser.evaluate("current.recipe_json")), JSON.parse(result.recipe));
      await browser.click("next");
      assert.notEqual(await browser.evaluate("current.recipe_json"), result.recipe);
    }
  }
  await browser.evaluate('$("family").value="family:analytic/linear"; $("family").onchange(); $("family-vary").checked=true;');
  const shapes = new Set();
  for (let i=0;i<4;i++) {
    await browser.click("next");
    shapes.add(await browser.evaluate('`${current.view.total_rows}/${current.view.features.length}`'));
  }
  assert.ok(shapes.size > 1);
  assert.equal(browser.exceptions.length, 0);
  await fs.writeFile(`${output}/results.json`, JSON.stringify({results,shapes:[...shapes],exceptions:browser.exceptions}, null, 2));
  console.log(JSON.stringify({results,shapes:[...shapes]},null,2));
} finally {browser.close();}
