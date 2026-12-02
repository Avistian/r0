# Original PFN parameter initialization

`NetworkSamplingRequest(mask_profile="pfn-original-individual", ...)` implements
the parameter distribution in the original PFN
[pinned MLP initializer](https://github.com/automl/TransformersCanDoBayesianInference/blob/9c20031b355923bdd456d5fcfe4e98092b016b97/priors/mlp.py#L126-L132).
The first weight matrix has dropout probability zero. Every subsequent weight
matrix and **every bias, including the first bias**, uses the declared probability
p. Each parameter is an independent Gaussian with standard deviation
`weight_scale / (1 - p)`, multiplied by an independent Bernoulli keep mask.
Masks are sampled once during construction and frozen across rows.

This is distinct from the existing P1/TabICL source profiles, which initialize
uniform biases. Those profiles retain their behavior. The new explicit profile
requires `families=("individual-sparse",)`, `weight_laws=("normal",)`,
`fan_in=False`, `scale_exponent=1`, `bias_scale=0`, and fixed dropout below one.
The zero bias-scale field is intentionally unused: source initialization owns
the bias law. Hyperprior bias-scale draws are rejected rather than ignored.
`NetworkDropoutHyperpriorRequest` can supply one unscaled authored Beta dropout
rate to this profile. Rates are never capped at 0.9 or 0.99; collapse to one or
nonfinite scale fails atomically instead of clipping. The construction budget
accounts for the additional retained bias-mask draws.

## Exact, adapted, and unknown

- **Exact distribution semantics:** first-matrix exemption, Gaussian parameter
  scales, all bias masks, independently sampled construction masks.
- **Adapted runtime:** r0 owns and records NumPy Gaussian/uniform draws rather
  than reproducing PyTorch's RNG trajectory or default tensor dtype. Multipliers
  are applied during evaluation; bias masks are baked into the frozen biases and
  separately retained as raw draws for replay.
- **Unknown:** selected Table 5 settings, search-grid mixture probabilities and
  a complete selected paper prior. This initializer does not establish source
  topology/activation/causal-readout/noise/preprocessing fidelity. Scientific
  quality and production throughput remain **NOT_MEASURED**.

## Reviewer inspection without tests

The public config combines an authored tiny architecture, Beta dropout and this
initializer. Generate a real CPU archive, then repeat to inspect resume:

```bash
python3 scripts/run_check.py r0 generate \
  --config configs/generation/network-pfn-initializer-cpu.json \
  --out /tmp/r0-pfn-initializer-artifact
```

The local run saved two tasks with no failures. Open
`groups/0/0/data-0.zip` using `generation.load_group(Path(...))`.
Decode the inner `json.loads(task.recipe_json)["recipe"]` using
`priors.recipe_from_dict`; replay checks include every bias-mask draw. Inspect
`recipe.network.request.dropout`, `.raw`, and `.function.blocks`: the first
matrix mask is all true while its bias has its own mask and inverse-keep scale.
The document's example is a capability witness, not a representative paper
benchmark or evidence of useful learning difficulty.

Retained archive inspection (both recipes passed complete replay):

| Task | Dropout | First matrix kept | First bias kept | First matrix scale | Later matrix scale |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.2114376596275058 | 8/8 | 0/4 | 0.1 | 0.1268130557094102 |
| 1 | 0.19390290147476694 | 8/8 | 4/4 | 0.1 | 0.12405453410383381 |

Repeating the command generated zero new tasks and reported both complete.
These are two realized samples, not an estimate of keep probabilities.

The same config was also consumed through the public online stream. Both tasks
had identical recipe JSON, inputs and targets to the offline archive. The stream
reported 2 acknowledged, 0 trained and 2 source-acceptance-unassessed tasks;
acknowledgement used `used_for_training=False`. Reproduce the comparison with:

```python
import json
from pathlib import Path
import torch
from r0.modules import generation as g

run = g.load_request(Path("configs/generation/network-pfn-initializer-cpu.json"))
saved = list(g.load_group(Path("/tmp/r0-pfn-initializer-artifact/groups/0/0/data-0.zip")))
with g.OnlineDatasetStream(run, workers=1) as stream:
    for previous, item in zip(saved, stream, strict=True):
        assert previous.recipe_json == item.task.recipe_json
        assert torch.equal(previous.inputs, item.task.inputs)
        assert torch.equal(previous.targets, item.task.targets)
        stream.acknowledge(item.task_id, used_for_training=False)
```

This checks delivery equivalence only: source acceptance is unassessed and no
training or difficulty qualification was performed.
