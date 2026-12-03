# Combined explorer verification

Source: `a802ebe30f822d984ff9844b368e174e7882914e`, containing PRs #301/#302
and the earlier integrated generator/explorer changes. These checks do not imply
that the branches are merged into main.

Actual pointer/keyboard walkthroughs passed against local port 8791:

- `node scripts/tree_response_explorer_browser.mjs 9241 http://127.0.0.1:8791/ /tmp/r0-response-integrated-browser`
- `node scripts/observation_compare_explorer_browser.mjs 9241 http://127.0.0.1:8791/ /tmp/r0-observation-integrated-browser`

The linked directories retain results, screenshots and downloaded diagnostic
records. Four tree component examples and MCAR/MAR/MNAR plus edited ordered
pipeline comparisons preserved active source identities and produced no browser
exceptions. These are local browser observations, not hosted or training evidence.

The response plot screenshots expose sparse axis labelling; an additional UI
follow-up is being prepared. Exact coordinate/output tables and JSON are already
retained. Do not treat this historical screenshot as proof of that follow-up.

## Combined checks

`make check` passed on the source above: 4,081 passed, 1 skipped, 2 deselected
in 276.71 seconds (4m36s pytest time). Static checks also passed. The full command
includes additional static-check time; the under-five-minute result is the default
test suite. See `make-check.log`.

Following it, `make smoke` and `make eval-smoke` were attempted in order. Both
exit 2 because `r0 train` and `r0 eval` are not implemented. Their retained logs
are not training loss or evaluation results. Hosted Colab remains unrun.
