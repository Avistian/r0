# Follow upstream generation steps

Generate a dataset, open **How it works**, and build its generation graph.
Choose **All upstream generation steps** beside the graph, then select a step.
Its complete retained input ancestry remains bright; unrelated steps fade but
remain selectable. **Immediate inputs and outputs** restores the compact view.
Generating or opening a task resets this presentation choice.

For a linear regression target, the highlighted chain includes inputs, weights,
raw projection, signal, noise and target. The split step is downstream and stays
faded. Selecting the input step reports zero upstream steps.

This view follows the saved generation process. It is not a causal-effect
estimate, nor a hidden-variable, inactive-unit or saturation classifier. Those
views require their own mechanism evidence. Highlighting changes no dataset,
parameters, row selections or saved recipe identity.

The actual pointer/keyboard walkthrough in
`scripts/trace_ancestry_browser.mjs` verifies the known linear chain, unrelated
split, source step, restored immediate connections, identity and regeneration
reset. Its local browser receipt and screenshot are under
`docs/evidence/issue-126-trace-ancestry/`. Hosted Colab remains pending.
