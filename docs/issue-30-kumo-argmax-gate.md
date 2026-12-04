# Kumo stage-specific softmax argmax gate

The [Kumo appendix A.4](https://arxiv.org/html/2611.23001v1#A1.SS4) enables a 0.15
argmax choice for softmax categorical features and classification targets from
stage 2 onward. The existing native argmax primitive did not bind this gate to
the sampled categorical-converter pipeline.

```python
from r0.modules import priors as p

prior = p.kumo_categorical_converter_prior(
    p.CategoricalConverterPrior(modes=("softmax_id", "softmax_disc", "softmax_int")),
    stage=2,
)
```

This explicit profile preserves caller converter catalogs and parameters while
selecting the existing source-logit policy. Stage 1 has no argmax gate; each
selected softmax converter in stages 2/3 draws an independent retained uniform,
with argmax selected when the draw is below 0.15. Neighbor converters are unchanged.
The per-converter independent gate, lowest-index ties and inherited source
nonfinite-logit replacement are explicit implementation conventions; no missing
joint source catalog or RNG trajectory is inferred. This is separate from
per-table Dirichlet catalog preferences.

The selected plan and converter use distinct versions without adding empty fields
to legacy records. Decoding validates the selected gate against its original
named draw. Active converters compute the same standardized scores, choose their
maximum and return one-hot conditional probabilities. They consume no emission
uniform. Width-preserving identity, representative-vector and repeated-integer
states retain their existing meanings. The deterministic path omits phantom
uniform ancestry from moment/provenance records and capture-intervention traces.

The [public config](../configs/generation/kumo-argmax-stage2-cpu.json) constructs
fresh multiclass tables. The [36-task receipt](examples/kumo-argmax/summary.json)
covers three stages and regression/binary/multiclass tasks, with original gate
records in nine cell files. Each selected gate equals its retained uniform
comparison; saved/online values, targets and records match, archive decoding
passes and resume attempts zero new tasks. Stage 1 has no active gates; stages 2/3
exercise both branches. These fixed addresses are branch witnesses, not a
frequency estimate of 0.15. No training was run.

Four initial tests failed on the absent interface/version. Focused new/legacy
checks include literal standardized scores, tie behavior, one-hot probabilities,
all three state representations, actual binary/multiclass target equations,
archive/online/resume and capture-only intervention provenance. Full source-prior
assembly and foundation-model benefit remain unestablished.

```sh
python3 scripts/run_check.py python scripts/kumo_argmax_walkthrough.py \
  --out /tmp/kumo-argmax-fresh
```
