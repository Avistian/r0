# How much more model fits on one A100?

The largest configured [profile](../../../../src/r0/modules/model/lib/tabicl_config.py)
has already fit the training boundaries with a different optimizer.
It is a reasonable **qualification candidate**. This experiment establishes
no maximum size and no score for a million tables at that size.

| Pair | Classifier | Regressor | Total weights | Cell width | Inducing states | Column, row and in-context layers |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Rehearsal | 7,344,750 | 7,968,619 | 15,313,369 | 80 | 64 | 2, 2, 8 |
| Larger | 27,552,250 | 28,544,983 | 56,097,233 | 128 | 128 | 3, 3, 12 |

These are separate transformers. Each example uses one of them. A
56.1M-parameter pair is **3.66 times the parameter inventory** of the
rehearsal. It spends about 28M active parameters on a task. A single
56M-parameter transformer running on every table would need its own test.

## Count model state without counting views twice

Run the [storage check](resident_state.py) in the repository's verification
environment from the repository root.

```sh
export PYTHONPATH="src:scripts:scripts/mixture366:scripts/mixture367"
python -B docs/verification/rehearsal/rising/resident_state.py
```

The check uses the rehearsal's FP32 Muon optimizer and two toy tables
of 64 rows and 12 predictors per specialist. It runs one full CPU update
for each task. Every parameter receives a gradient. After that, count the
unique storage still held by the two learners. Keep both sets of gradients
for the first reading and clear them for the second.

| Pair | FP32 weights | Packed copies | With gradients | After clearing gradients |
| --- | ---: | ---: | ---: | ---: |
| Rehearsal | 61,253,476 B | 20,655,360 B | 0.210 GiB | 0.133 GiB |
| Larger | 224,388,932 B | 79,211,520 B | 0.774 GiB | 0.492 GiB |

Let W be the weight bytes and P be the bytes in the separate packed
query, key and value matrices. The [optimizer](../../../../scripts/mixture367/tabicl_optimization.py)
views most parameters directly. Counting all optimizer matrices again
would double-count that memory. For these networks, parameters and
gradients each cost W + P bytes. The momentum buffers add W. The two
readings therefore cost 3W + 2P and 2W + P. The counts agree with the
actual distinct tensor allocations.

## Estimate one activation

Consider a batch of two full 60,000 × 512 tables. The [column encoder](../../../../src/r0/modules/model/lib/tabicl_schedule.py)
produces a vector per cell, before the row blocks pool the predictors.
A single BF16 tensor of that shape at width 128 occupies

```text
2 × 60,000 × 512 × 128 × 2 bytes = 15,728,640,000 bytes = 14.65 GiB
```

At width 80 it occupies 9.16 GiB. Just that difference is nearly ten
times the increase in measured state with gradients. This calculation
isolates one tensor. It omits simultaneous intermediates, autograd
storage, gradients of activations, transient optimizer workspaces, kernel
temporaries and allocator reservations. Adding it to the CPU state cannot
predict the peak on an A100.

## Verify the memory schedule and then the pace

In the [earlier live test](../../graph-supply/qualification.md), both larger
models were resident with fused AdamW. With microbatches of two at width
512, peak allocated memory was 67.24, 68.34 and 68.03 GiB in A, B and C.
[The results](../../graph-supply/gate-live.csv) measure the step after warm-up.
Other tests used [separate Muon learners](../../graph-supply/a100.md).

Run the [batch replay](model_capacity.py) on the rehearsal shape lists.
At the larger size its general memory planner keeps all 9,153 control
microbatches. It splits 9,082 of 12,645 rising microbatches, giving 24,221
in total. This replay never merges batches or changes the examples.
It predicts neither a measured speed nor the optimizer updates after
accumulation.

The useful next check is the larger pair with the **actual** optimizer,
widths, checkpoint plans and active feeder. Verify both heads at all
three boundaries, then measure the variable-shape workload including
startup, input stalls, validation and saves. Compare measured stage times
with the [cost scenarios](results.md). A successful memory check alone
does not qualify a 50M run.
