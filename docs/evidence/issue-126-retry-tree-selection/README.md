# Retry source and original-row tree selection

Source: `feat/explorer-retry-tree-selection`, based on PR309 (`7f2652d9`).
The evidence belongs to the source files in this commit; browser processes loaded
this checkout, not the integration checkout. No cloud runs or fitting substitutes.

## Behavior

- Retried TabICL uses the last retained attempt's actual fitted runtime. The public
  retry trace validates custody and applies its retained output-to-source row
  permutation; `raw-` component bindings preserve that order. Responses export
  output/source row identities, selected attempt, acceptance and exhaustion.
- TabForest consumes the completely replay-validated emitted feature matrix in its
  retained fit, before target quantile mapping. The real preset has one tree with
  1,665 nodes, not more than 64 trees. Its earlier generic error obscured the
  actual 1,024-node caller cap; explicit 4,096-node authorization permits inspection.
- Large row-owned forests show only trees owned by requested original rows,
  reporting retained/shown totals and truncation. Response evaluators still use
  the exact original owner's complete retained ensemble. All other reductions
  and boundary probes remain unchanged. Caller limits still reject oversized
  selected subsets; no arbitrary tree truncation occurs.
- Large diagrams collapse only off-path subtrees in the display, label that scope,
  and offer full topology. All retained nodes remain in JSON. Inspection caps are
  now accessible for request presets in independent collapsed settings; defaults
  and generation/archive limits are unchanged.

## Checks

`focused.log`: 33 related tree, response, XGBoost and new cases pass.
`final-focused.log`: four new cases pass after final original-row mapping cleanup.
`nonidentity.log`: additional real tree retry with repaired nonidentity row order
passes against independently inspected retained source rows (five new cases total).
Only the approximately one-second 80-owner case enters the default fast manifest;
actual source/archive and larger-population cases remain focused/exhaustive.

`browser.log` and `results.json`: actual pointer/keyboard walkthrough, no JS
exceptions. Both source presets reject default insufficient caps and succeed only
when explicit larger caps are entered. Real response JSON downloads and unchanged
episode identities were checked. TabForest compact/full topology were both
checked. The edited direct-forest request retains 160 trees; rows 79/0 select four
and response baseline ownership remains 79. Caps remain accessible and unchanged
after switching to Linear. Screenshots were visually inspected.

The initial browser fixture used seed27, whose TabForest tree did not exceed the
node cap; the final fixture explicitly uses seed28/task0. The first 80-owner
request used depth2 and exceeded source admission; the final bounded fixture uses
depth1. Neither refusal was bypassed. Broad surface ranges on the large fitted
model correctly exceeded the 289-point boundary-probe cap; the final walkthrough
narrows around an actual root threshold rather than dropping probes.

Full integrated `make check` remains the parent integration workflow's pending
gate. Training/evaluation smoke commands are not implemented on this base.
Historical bare compiled soft networks still lack source topology receipts and
remain explicitly unavailable. This is not a downstream training-benefit claim.
