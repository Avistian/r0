# Inspect inactive and saturated network activations

Generate or open a network dataset. In **How it works**, build the generation
graph for the original rows you want to inspect. Choose **Inactive / saturated
network activations** beside the graph. Supported activation steps with flags
remain bright. Other steps remain selectable and fade unless selected.

Select a highlighted activation to read its per-channel boundary fractions.
These use the existing generator diagnostics on the requested original rows,
before activation output scaling and subsequent noise. ReLU reports nonpositive
arguments; tanh and sigmoid report tails within 1e-6 of their boundaries.
At least 95% boundary rows triggers the corresponding inactive/saturated flag.
Constant activation transforms have a separate flag. No task is rejected or
resampled. A finite inspected subset does not establish global inactivity.

The included authored example has a ReLU with constant inputs -1, 0 and 20,
followed by tanh(20). Its ReLU boundary fractions are [1, 1, 0] and its tanh
fraction is [1], including when inspecting rows 9, 2, 9. An additional public
regression checks activation-before-affine geometry: two inactive input channels
can still produce a nonzero output bias. Output zeros are not used to infer
inactivity.

Use **Immediate inputs and outputs** to return to the ordinary view. Opening or
generating a task resets this presentation choice. Dataset values, recipe
identity and existing fitted parameters are unchanged.

This view currently annotates retained structural-network activation steps,
including those inside network input views and mechanisms using the same trace.
Other mechanism families and activations without a supported diagnostic remain
explicitly unassessed. Hidden-variable and structural-disconnection views are separate; this overlay
does not infer either. No downstream training benefit is inferred here.

Evidence is under `docs/evidence/issue-126-network-diagnostics/`. The public test
first failed on the missing diagnostic metadata, then passed. The focused run
covers 52 network diagnostic/target/inspection cases. The pointer/keyboard script
`scripts/network_diagnostics_browser.mjs` replays the committed example record,
checks flags, fractions, fading, identity, view reset and family switching.
Combined `make check` passed on source `62913039`: 4,107 default tests in
267.72 seconds, plus all static gates. See the integrated evidence subdirectory.
Hosted Colab remains pending.
