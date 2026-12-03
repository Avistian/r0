// Run with Node 24+: property-local float tokens survive editor navigation/edits.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
const context=vm.createContext({});
vm.runInContext(fs.readFileSync('src/r0/modules/explorer/lib/web/recipe_json.js','utf8'),context);
const result=vm.runInContext(`(() => {
  const recipe=parseRecipeJSON('{"matrix":[[1.0,2.0]],"nodes":[0,1],"rows":16,"nested":{"weight":1e0},"split":"9007199254740993"}');
  recipe.rows=32;
  recipe.matrix[0][1]=3;
  const edited=recipeJSONStringify(recipe);
  const restored=recipeJSONStringify(parseRecipeJSON(edited));
  const manual=recipeJSONStringify(parseRecipeJSON(edited.replace("1.0", "3.0")));
  let refused=false;try {parseRecipeJSON('{"split":9007199254740993}');}catch {refused=true;}
  return {edited,restored,manual,refused};
})()`,context);
assert.match(result.edited,/1\.0/);
assert.match(result.edited,/1e0/);
assert.match(result.edited,/"nodes": \[\s+0,\s+1\s+\]/);
assert.match(result.edited,/"rows": 32/);
assert.doesNotMatch(result.edited,/2\.0/);
assert.equal(result.restored,result.edited);
assert.equal(result.refused,true);
assert.match(result.manual,/3\.0/);
console.log('PASS: float token preservation, integer indices, edits, navigation and split guard');
