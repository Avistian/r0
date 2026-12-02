# Original PFN scaled-Beta integer bins

`NetworkBetaIntegerPrior(alpha=1.1, beta=2, minimum=2, maximum=5)` is a
separate architecture law for `NetworkHyperpriorRequest.depth` and `.width`.
It implements the integer conversion in the original PFN
[pinned sampler helper](https://github.com/automl/TransformersCanDoBayesianInference/blob/9c20031b355923bdd456d5fcfe4e98092b016b97/priors/utils.py#L64-L70):

```text
minimum + round(U * (maximum - minimum + 1) - 0.5)
```

The minimum is added after Python ties-to-even rounding. With bounds 2 and 5,
U values 0.1, 0.25, 0.5, 0.75, 0.9 produce 2, 2, 4, 4, 5 respectively.
In particular this differs from the existing affine Beta scalar, which rounds
`2 + 3*U`. Existing `NetworkBetaPrior` records retain their authored semantics.

The new `network-beta-integer-prior-v1` record freezes both bounds and shapes.
r0 obtains U from two independent unit-scale Gamma draws; it reproduces the
Beta distribution and integer conversion, not the source NumPy Beta RNG
trajectory. Raw Gamma draws and the pre-round transformed value are retained;
`quantile` remains null. Exact interior boundary ties use the source's rounding
rule. Floating-point fractions collapsed to 0 or 1, nonfinite arithmetic, and
operational dimension-cap failures reject with all sampling streams restored;
there is no clipping or retry. Bounds must be nonnegative exactly representable
integers. This law is deliberately admitted only for architecture, not weight
scale, bias scale, or innovations.

## Reviewer inspection without tests

Run this tiny CPU example in a fresh output directory, then repeat the command:

```bash
python3 scripts/run_check.py r0 generate \
  --config configs/generation/network-beta-integer-cpu.json \
  --out /tmp/r0-pfn-bin-artifact
```

The first run produced 2 completed tasks, zero failures, and saved a real group
archive at `groups/0/0/data-0.zip`; a repeat resumes the same configuration.
Open that archive with the public `generation.load_group` API and inspect each
`recipe_json`: both architecture laws retain their versions, bounds and shapes,
while realized widths and raw Gamma draws remain inspectable. Decode the inner `json.loads(task.recipe_json)["recipe"]` through
`priors.recipe_from_dict`, which validates replay. In the retained two-task run,
both realized widths were `(3, 3, 1)`. Task 0 pre-round depth/width values were
0.1324815400495728 / 0.012867987904709333; task 1 values were
0.1305393049915805 / 0.317379286871206. Both became depth 2 and width 3
after rounding and adding their respective minima. Resume generated zero new
tasks, reporting both existing tasks complete.
The example is intentionally an authored small profile, not a selected PFN
configuration or a throughput benchmark.

This resolves the integer-conversion portion of `PFN.function.05–06`.
[Table 5](https://arxiv.org/html/2112.10510v1) lists search-grid alternatives;
selected settings and mixture probabilities remain **UNKNOWN**. Original PFN
parameter initialization/masking, complete profile assembly, and scientific
comparison remain separate qualifications. Performance and downstream quality
are **NOT_MEASURED**.
