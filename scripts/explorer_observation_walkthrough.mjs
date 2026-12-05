// Exercise saved observation graph routing through the actual Explorer UI.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import {openBrowser} from "./explorer_browser.mjs";

const output = process.argv[2] || "outputs/issue349-fix/browser-observations";
const cases = JSON.parse(await fs.readFile("tests/fixtures/family-browser-cases.json", "utf8"));
const browser = await openBrowser(9247, "http://127.0.0.1:8766/", output);
const results = [];
try {
  await browser.waitFor("datasetFamiliesInitialized && !busy");
  for (const test of cases) {
    await browser.evaluate(`
      $("family").value=${JSON.stringify(test.family)}; $("family").onchange();
      $("family-mechanism").value=${JSON.stringify(JSON.stringify(test.mechanism))};
      $("family-mechanism").onchange();
      $("rows").value=32; $("rows").onchange();
      $("context").value=16; $("context").onchange();
      $("features").value=4; $("features").onchange();
      $("task-type").value="regression"; $("task-type").onchange();
      $("seed").value=739; $("task-id").value=0;
    `);
    assert.equal(await browser.evaluate('$("features").disabled || $("task-type").disabled'), false);
    await browser.click("generate");
    await browser.evaluate('document.querySelector("[data-view=mechanism]").click()');
    await browser.waitFor("!busy");
    const graph = await browser.evaluate("generationGraph");
    assert.equal(graph.kind, test.kind);
    if (test.kind === "missing_observation") {
      assert.equal(graph.nodes.find(n => n.id === "observed-inputs").values[0][0], null);
    }
    const original = await browser.evaluate("current.recipe_json");
    await browser.click("replay");
    assert.deepEqual(JSON.parse(await browser.evaluate("current.recipe_json")), JSON.parse(original));
    assert.ok(await browser.evaluate('generationGraph?.nodes.length > 0 && $("generation-graph").children.length > 0'), "Replay must retain a visible generation graph");
    await browser.click("open");
    assert.ok(await browser.evaluate('generationGraph?.nodes.length > 0 && $("generation-graph").children.length > 0'), "Open must retain a visible generation graph");
    await browser.screenshot(`observation-${results.length}.png`);
    results.push({name:test.name, kind:graph.kind, nodes:graph.nodes.length, replay:"PASS"});
  }
  assert.equal(browser.exceptions.length, 0);
  await fs.writeFile(`${output}/results.json`, JSON.stringify({results, exceptions:browser.exceptions}, null, 2));
  console.log(JSON.stringify(results, null, 2));
} finally {browser.close();}
