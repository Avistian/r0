# Observed-parent chain boundary

Publication parent: immutable `15c883059e74d7739cd1686e2fa98d8408a809a8`, branch `review/explorer126-through337`.

## Genuine before / after

- [Explorer before](explorer-before.txt): four public cases accepted a functional source carrying an outer observation receipt. Both simple and ordered masks kept the ordinary recipe version, so version-only admission let `chain_controls` and `chain_append` through. Append actually produced a new chain instead of refusing.
- [Constructor before](construction-before.txt): four public GraphConstruction cases likewise accepted observed GP and row-population sources, dropping the outer receipt.
- [Publication results](focused.txt): all eight cases now pass on the publication parent. The interface refuses before an attempted save or source decode; source files keep bytes/mtimes and the active Explorer task stays the same. Plain GP/row sources still construct and generate.

The guard requires the existing four-key unobserved record envelope: recipe, seed, task_id, execution. It does not unwrap, reinterpret or apply observations to a new chain. The UI disables nested controls for other envelopes. Other observation and source-generation APIs remain separate.

## Browser evidence and limits

The root verifier supplied [browser result](browser.json) and [screenshot](observed-chain-refusal.png) from an actual pointer/keyboard workflow on `/tmp/r0-explorer-frozen-chain-ui`: a genuine ordered-observation archive retained its episode record and displayed disabled chain controls, with no browser exceptions. That working checkout also included pending fitted/XGBoost UI additions. This is supplementary behavior evidence, not an exact publication-head browser run. The eight public cases above were independently rerun on this publication branch.

Mandatory commit hooks are required. No fast default-suite additions. Combined integration `make check` remains pending root qualification; training/evaluation smoke targets remain unimplemented. No downstream learning-benefit claim.
