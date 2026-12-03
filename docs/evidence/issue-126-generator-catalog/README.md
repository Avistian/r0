# Shared generator picker

The main picker now includes every preset returned by the existing construction
catalog, with its original source/adaptation name. Groups distinguish functions,
networks, transformed observations, and causal graphs/compositions. The same
Generate button dispatches to the existing shared construction/session API.
Advanced source controls remain available; this adds no new generator algorithm.

For explicit/Cauchy/geometry/attachment/motif graphs, authored native graphs and
sampled/authored standalone networks, the common row control edits the top-level
task and preserves its context fraction. Structural feature/target geometry stays
fixed; advanced controls expose it. Other construction lifecycles retain their
preset population settings rather than guessing how nested fitted/reference
populations should resize. Each construction draft is retained during navigation.

## Evidence

`node scripts/catalog_explorer_browser.mjs 9231 http://127.0.0.1:8773/ /tmp/catalog`
uses visible pointer/keyboard input to select an explicit causal graph and dense
standalone network, generate each without opening advanced settings, change rows,
restore a construction draft, and return to basic linear generation. It asserts
that the picker contains exactly the basic plus complete existing construction
catalog. Screenshots show actual generated datasets.

This is catalog/UI evidence, not execution qualification of every preset. Full
T29/T30 portfolio additions, scientific usefulness, and hosted interactive Colab
remain separate and incomplete. The basic-generation browser regression is also
run against this page; no simulated hosted execution is claimed.
