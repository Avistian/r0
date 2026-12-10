# Saved fixed-parameter examples

These three synthetic teaching tasks include actual predictor inputs, raw/decoded
outputs, intermediate tensors, weights and independent attention arithmetic.
`generation.json` records seed 31, task ID 0, the recipe and the explicit four-query
selection. `privileged-task.zip` retains the full 16-row task and mechanisms separately;
its checksum is in `privileged-task.json`. Do not pass that truth to the learner.

Replay from the repository root without training or regeneration:

```python
from pathlib import Path
from r0.modules.model import replay_inspection

for kind in ("regression", "binary", "multiclass"):
    report = replay_inspection(Path("docs/learn/0031-examples") / kind)
    print(kind, report.prediction.values)
```

Generate self-contained HTML and fresh timing/RSS measurements with
`scripts/learner_walkthrough/run.py`. The HTML is deliberately regenerated from
saved computations instead of checking hundreds of kilobytes of tensor markup
into Git. The notebook uses the same renderer. Hand calculations include the
actual first-query Q/K/V vectors, scores, weights and one readout coordinate.

The nearby `0031-coverage.json` records a finite 41-case matrix: 40 successful
CPU forward/chunking witnesses and one retained extreme-target inverse-overflow
rejection. Recreate full matrix artifacts with `scripts/learner_walkthrough/coverage.py`.
Fitted snapshots establish input compatibility, not fresh tree-fitting evidence.
The teaching weights are random, not trained, and the probabilities/quantiles do
not establish quality or calibration. Hosted Colab, GPU and browser rendering
are NOT_RUN; notebook Python cells were executed locally.
