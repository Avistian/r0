# TabICL three-phase row curriculum

`configs/generation/tabicl-paper-row-curriculum.json` binds the existing dynamic
TabICL source constructor to the three row-count phases in
[TabICL v1 Appendix D.1](https://arxiv.org/html/2502.05564v1#A4.SS1), inventory
`I1.boundary.02`. The manifest is lazy: writing it does not generate52million tables.

| Phase | Optimizer steps in paper | Datasets per step | Planned datasets | Global start | Rows |
| --- | ---: | ---: | ---: | ---: | --- |
| First |100000|512|51200000|0|1024 fixed|
| Second |2000|512|1024000|51200000|log-uniform1000–40000|
| Third |50|512|25600|52224000|uniform40000–60000|

The independent arithmetic total is52249600 datasets. Logical microbatch sizes
are4,1,1. Generation task IDs represent datasets, not optimizer steps. Stage3
freezes all model components except the ICL transformer in the paper; this
manifest does not execute or certify that optimizer behavior. Preparing shards
out of order is allowed and does not prove training consumption order.

The source row sampler supplies its existing integer floor/half-open interval
conventions and addressed r0 RNG. The example uses explicit bounded feature cap4,
context fraction0.5, subgroup size1 and the existing source MLP/tree mixture.
These are named operational controls, not evidence that every paper hyperprior,
mixture realization or model training detail has been reproduced.

```sh
python scripts/inspect_i1_curriculum.py --out /tmp/i1-curriculum-evidence
```

The script freezes six task IDs before generation, checks exact phase allocations,
reconstructs sampled rows from retained primitive draws using scalar mathematics,
and retains each saved-generation outcome. Successful outputs are compared with
online generation, resumed without regeneration, and acknowledged as zero training.
It does not replace failed tasks or clip their row counts.

The retained bounded receipt has two successful1024-row datasets with equal
saved/online tensors and zero resume attempts. The5504-row selected second-phase
task fails the actual-population XGBoost1024-fit-row limit. The other second-phase
task has24875rows; the two third-phase tasks have49685/50898rows. These three
fail the existing20000-row task-carrier limit. Their failures remain failures,
not missing samples or successful small substitutes.

Consequently this is implemented, inspectable schedule/configuration evidence,
not full delivery of the source's final two stages. A separately versioned high-row
carrier may extend the source route; ordinary old request limits and unsupported
observation stages must retain their admission checks. Actual tree-backend scale
is a separate resource contract. Source-scale training, usefulness and throughput
are NOT_MEASURED.
