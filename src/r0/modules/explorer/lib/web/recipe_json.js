"use strict";
// Retain numeric tokens by owning object/property, never by numeric value.
const recipeNumberTokens = new WeakMap();
function parseRecipeJSON(text) {
  if (typeof JSON.rawJSON !== "function") throw new Error("This editor requires a browser with lossless JSON number support.");
  return JSON.parse(text, function(key, value, context) {
    if (key === "split" && typeof value === "number" && !Number.isSafeInteger(value)) throw new Error("Write large split identifiers as quoted decimal strings to preserve every digit.");
    if (typeof value === "number" && context?.source && /[.eE]/.test(context.source)) {
      let tokens = recipeNumberTokens.get(this);
      if (!tokens) recipeNumberTokens.set(this, tokens = new Map());
      tokens.set(key, context.source);
    }
    return value;
  });
}
function recipeJSONStringify(value) {
  return JSON.stringify(value, function(key, item) {
    const token = recipeNumberTokens.get(this)?.get(key);
    return token !== undefined && typeof item === "number" && Object.is(Number(token), item)
      ? JSON.rawJSON(token) : item;
  }, 2);
}
