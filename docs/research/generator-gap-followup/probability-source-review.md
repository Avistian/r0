# Independent limited source review — PR274

Reviewed exact clean head `949a4dba099ed67c26a4c7eb7e7de7096f687093` in `/tmp/r0-observed-probabilities`.

Verdict: no additional concrete blocker found in the requested scope. This is read-only source review, not independent test execution, a numerical campaign, or a general posterior proof.

- The new logits use restored current observed coordinates and retained affine controls. Original inputs are consulted only for inverse-roundtrip and amplified logit-error refusal; projected active coordinates are not supplied from originals.
- Linear weights, separation, offsets, binary sigmoid and multiclass softmax match the existing source adapter. Zero separation legitimately removes all feature dependence.
- Native support requires a direct frozen linear target, zero target innovation, no target pipeline, and all channels of continuous parents. Native evaluation uses the same continuous state/readout values and parent concatenation order. Discrete parent states, hidden parents and target descendants are conservatively refused. Temperature and frequency log biases agree algebraically with native evaluation.
- Both linear and native branches bound absolute inverse error after coefficient/separation/temperature amplification and refuse nonfinite or greater-than-1e-12 bounds. The retained tiny-parent/high-gain regression test exercises the previously missing guard. This is a finite floating-point tolerance, not a proof of quantization-aware Bayesian inference; the documentation explicitly makes that distinction.
- Public explain_generation calls inspection_record before observation dispatch; inspection_record rejects quality_retry. The helper also refuses quality metadata defensively. The actual saved-v3 test retains that public refusal. This change does not establish a selected-cohort conditional or bypass v3 custody.
- Documentation explicitly conditions on the frozen mechanism/controls, excludes realized context-label conditioning and parameter posterior integration, and leaves generic/v3 support unavailable. Existing task probability buffers and training data are not changed.

Inspected the two new probability modules, observation inspection insertion, generation inspection admission, native recipe/state/evaluation constraints, linear signal/label equations, tests and scope documentation. No reviewed checkout files were modified and no tests or heavy checks were run.
