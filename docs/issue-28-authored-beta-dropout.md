# Authored unscaled Beta dropout

PFN.function.07 includes the original PFN hyperparameter search's dropout options.
[PFN Table 5](https://arxiv.org/html/2112.10510v1) lists Beta(1.1, 1.4),
Beta(1.1, 2), Beta(1.1, 4), Beta(2, 1.4), Beta(2, 4), and fixed 0 or 0.5.
These are search candidates, not evidence of a selected final profile or mixture
weights. The existing `p1-beta` option instead samples shapes and multiplies its
rate by 0.9; it remains a separate unchanged law.

`NetworkDropoutHyperpriorRequest` adds a versioned profile with a required
`NetworkBetaPrior` dropout field. Alpha and beta must be explicit positive finite
shapes. The rate has unscaled [0, 1] support: low=0, high=1, offset=0, no rounding.
Other finite positive shapes are selectable beyond-paper options. Existing fixed
rates, including 0 and 0.5, remain available through `NetworkSamplingRequest`.

The sampler draws two independent unit-scale Gammas and takes their ratio once
per constructed network. It retains both raw values, their shapes, initial/final
stream state and the resolved scalar. All individual-edge masks then use that
same realized rate and remain frozen across rows, reordered inputs and query
chunks. A collapsed/nonfinite Gamma ratio fails with transaction rollback; there
is no replacement draw or clipping.

The new profile requires a generic individual-sparse template with its unused
fixed dropout field set to zero. Existing PFN/TabICL source-mask profiles exempt
the first layer and cap rates at 0.99; they are excluded here to prevent hidden
clipping. This is an explicit r0 frozen-edge composition of the paper-listed
rate laws, not a complete reproduction of the paper's neural prior. Dense,
block-sparse and other unused/ambiguous mask combinations are rejected.

The old profile dataclass, serialized fields, named/raw stream ordering and
`p1-beta` path are unchanged. The new request uses
`network-dropout-hyperprior-request-v1` inside the existing replay-bound sampled
network envelope; admission reserves the additional scalar before sampling.

The headless example is
[`configs/generation/network-beta-dropout-cpu.json`](../configs/generation/network-beta-dropout-cpu.json).
It explicitly selects Beta(1.1, 1.4), uses small fixed architecture controls, and
wraps construction with `per-task` so different task IDs construct new networks:

```sh
r0 generate --config configs/generation/network-beta-dropout-cpu.json --out /tmp/beta-dropout
```

Re-running the command resumes the same output. Without the `per-task` wrapper,
a fixed construction seed remains a frozen source and is not classified as fresh.
The API accepts the new profile through `hyperprior_request_from_dict` and
`sample_hyperprior_network`; saved recipes replay the complete scalar/mask custody.

Focused fixtures cover all five shapes against an independent Gamma oracle,
actual mask thresholds, an unscaled rate above 0.9, frozen row/chunk behavior,
invalid compositions, failed-draw rollback, tampering, legacy wire fingerprints,
fresh-source admission, and actual CLI/archive/resume. Raw evidence is ignored in
`docs/evidence/issue-28-beta-dropout/`. These fixtures do not measure downstream
benefit or establish a final paper profile; full suite and training checks are
reported separately.
