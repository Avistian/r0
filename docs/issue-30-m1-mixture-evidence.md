# M1 finite mixture versus scientific distinctiveness

[Mitra v1 §3.2](https://arxiv.org/html/2510.21204v1#S3.SS2) defines diversity and
distinctiveness through a cross-prior generalization matrix of separately
pretrained foundation models. Its performance vector additionally evaluates
those models on real datasets. Raw function agreement is a different diagnostic;
it cannot supply those quantities.

[Table 6 and §4.7](https://arxiv.org/html/2510.21204v1#S4.SS7) use half SCM and
half equally weighted tree priors: decision tree, ExtraTrees, gradient boosting,
random forest and directly sampled random forest. This packet binds those six
roles and integer weights `50:10:10:10:10:10` to existing public components.

## Retained bounded evidence

The [report](examples/m1-composition/report.json) records the first addressed task
ID selecting each role. An independent seeded integer-ticket calculation checks
every selection inspected before all six roles occur. Each selected request then
produces an actual saved task, an identical online task, a frozen recipe replay
and zero new resume attempts. This is stratified branch coverage, not a measured
frequency campaign or a cherry-picked quality cohort.

Component constructors reuse the explicit finite profiles in PR237: one frozen
nonlinear SCM, four tiny fitted tree backends and one direct forest. There is no
hybrid SCM role, and these weights are distinct from the M2 seven-role mixture.
The inherited component shapes, SCM architecture and backend plans are authored
finite choices; complete M1 component-prior equivalence remains unverified.

```sh
python scripts/m1_composition_walkthrough.py --out /tmp/m1-composition-new
```

[The runnable request](../configs/generation/m1-mixture-cpu.json) is also retained.
The script writes the complete request and retained result. It never
trains a foundation model, reads real data, or uses model predictions to filter
generated tasks. Scientific cross-prior diversity/distinctiveness, the real-data
performance vector, sample efficiency and downstream benefit remain
`NOT_MEASURED`. That is external experimental work, not a missing categorical
selector or a reason to reinterpret task agreement as the paper's metric.
