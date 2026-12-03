# Converted preset shared matrix contract repair

The main picker presets **Typed categorical converter pipelines** and
**Typed converters + innovations (r0 extension)** failed at construction seed17
with `categorical choice contract changed for a cached name`. The failure
reproduced twice with16rows and without query seed/task inputs: it occurs while
planning, before dataset generation.

Cause: root/graph functions declare Gaussian-only matrix choices, while the
converter's default function declared a broader catalog under the same shared
`random_matrix_type` decision name. The preset now gives converter functions the
same matrix prior. Its default function catalog and all converter modes remain
available. No generator sampling/cache/decoder guard changes.

Counterfactuals retained: unchanged preset fails; aligning only matrices succeeds;
changing only converter functions to linear still fails. The public catalog /
GraphConstruction regression failed before the patch and passes for both presets,
including exact generated-task replay.64cases (both presets, construction seeds
0–31, dataset seed23/task29) generated64×3inputs. This is bounded seed evidence,
not all possible hyperparameters or downstream benefit.

Actual pointer/keyboard browser checks select each preset, enter construction
seed17 and dataset seed23/task29, generate, inspect rows9,2,9, and reopen the saved
archive with exact recipe/episode identity. Zero JavaScript exceptions. Script:
`scripts/converted_preset_browser.mjs`. The old inconsistent request still refuses;
existing generated archives are not rewritten. Full combined checks remain pending.
