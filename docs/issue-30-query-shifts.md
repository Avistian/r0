# Query-only affine covariate shifts

[O’Prior §2.3, equation 11](https://arxiv.org/html/2605.18971v1#S2.SS3)
describes affine query-feature perturbations with parameters scaled relative to
support dispersion (`OP.observation.48`). `QueryShiftSpec` implements explicit
per-column controls and adds raw and support-centered coordinate options. The
paper's full parameter distribution is not specified here; no reproduction of
an undisclosed hyperprior is claimed.

For query values x, multiplier a, offset b, support mean m and scale
`s = max(population_std, scale_floor)`, the three coordinate options are:

| `coordinates` | Query output | Offset units |
| --- | --- | --- |
| `raw` | `a*x + b` | Input units, no fitted statistics |
| `support-scaled-offset` (default) | `a*x + b*s` | Support standard deviations |
| `support-centered` | `m + a*(x-m) + b*s` | Support standard deviations |

The population standard deviation uses `ddof=0`; the positive floor defaults to
1e-8. These are explicit r0 numerical conventions. Constant support is valid and
its zero deviation/effective floor remain in the receipt. Multipliers may be
negative (reversal), zero (query collapse), or positive. There is no rejection
of low-variance tasks or silent rescaling/clipping. Nonfinite output rejects.

Calibration uses only the designated support rows, including noncontiguous or
reordered partitions. The support/query indices must partition every row exactly
once, with neither partition empty. Altering query values cannot change the fit.
Support rows and unselected columns are unchanged by this operation. It neither
uses nor changes labels, including for binary and multiclass source tasks.

```python
import torch
from r0.modules import priors as p

inputs = torch.tensor([[1.0], [10.0], [5.0], [-2.0]], dtype=torch.float64)
shifted, receipt = p.apply_query_shifts(
    (p.QueryShiftSpec(0, multiplier=2.0, offset=1.0),),
    inputs,
    torch.tensor([0, 2]),
    torch.tensor([1, 3]),
)
assert shifted[:, 0].tolist() == [1.0, 22.0, 5.0, -2.0]
assert receipt["fits"][0]["mean"] == 3.0
assert receipt["fits"][0]["population_std"] == 2.0
```

Use `ObservationRequest(..., query_shifts=(...))` for saved generation. Shifts run
**after** support moments, quantile maps and measurement stages, and **before**
typed encodings, missingness and imputation. Thus calibration describes the
feature values at that stage, not necessarily original source units. A continuous
column may subsequently be discretized; already categorical, ordinal, binary or
count columns reject affine shifting. Mask probabilities driven by shifted
features can differ on query rows; imputation still fits only observed support.
Other explicitly configured stages can change support values or labels, but
adding a query shift leaves their support calibration and random streams intact.

The v9 observation receipt retains complete specs, fit values and support sample
digests, exact partitions and an input binding. Save/load validation recomputes
the shift before verifying typed values and mask/imputation outcomes. Original
raw features remain privileged and exactly restorable, even after collapse or
discretization. Request-bound resume rejects different controls. Omitting shifts
preserves earlier observation envelopes and campaign identities.

```sh
r0 generate --config configs/generation/query-shifts-cpu.json --out shifted-data
r0 generate --config configs/generation/query-shifts-cpu.json --out shifted-data
```

The example combines all three coordinate systems with preprocessing,
heteroscedastic measurement noise, imputation and normalized/mixture-perturbed
targets. The second invocation resumes completed IDs. This is an explicit
headless generator option, not a new production campaign quota. Sampled shift
hyperpriors, subgroup interactions, shared confounding, support shortcuts,
seasonal/regime drift and joint resource/diversity qualification remain separate
work. No downstream robustness improvement is asserted from these checks.
