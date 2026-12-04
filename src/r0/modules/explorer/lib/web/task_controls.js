"use strict";
function taskControls(recipe) {
  if(["gp-intervention-chain-r0-v1", "row-population-chain-r0-v1", "population-xgboost-intervention-chain-r0-v1"].includes(recipe.version))return taskControls(recipe.source);
  if(recipe.version==="intervention-chain-r0-v1")return taskControls(recipe.origin);
  if(recipe.version==="sampled-batch-intervention-policy-v1")return taskControls(recipe.request.source);
  if(recipe.version==="matched-batch-graph-intervention-v1")return taskControls(recipe.source);
  if(recipe.version==="actual-batch-graph-recipe-v1")return recipe.batch.request.task;
  if(recipe.version==="actual-typed-batch-graph-recipe-v1"){
    const request=recipe.batch.request, width=request.vocabularies.length, cardinality=request.target_vocabulary.length;
    return {...request,features:width,active_features:width,signal_features:width,task_type:cardinality===0?"regression":cardinality===2?"binary":"multiclass",classes:cardinality,noise_ratio:0,separation:1};
  }
  if(["population-xgboost-graph-v1", "sampled-population-xgboost-graph-v1"].includes(recipe.version))return taskControls(recipe.base);
  if(isCalibratedArchive(recipe))return taskControls(recipe.original);
  if(recipe.version==="recursive-population-graph-intervention-v1")return taskControls(recipe.change.base);
  if(recipe.version==="gp-root-intervention-v1")return taskControls(gpRootEnvelope(recipe).base);
  if(["gp-root-calibration-v1","gp-root-calibration-query-v1"].includes(recipe.version))return taskControls(recipe.original);
  if(recipe.version === "gp-root-dag-v1")return taskControls(recipe.base);
  if(recipe.request?.base)return taskControls(recipe.request.base);
  return recipe.runtime?.task || recipe.graph?.runtime?.task || recipe.request?.source?.task || recipe.source?.task || recipe.recipe?.task || recipe.request?.task || recipe.task || recipe;
}
