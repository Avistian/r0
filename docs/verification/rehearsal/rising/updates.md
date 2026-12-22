# The smallest step in a batch-size sweep

A dynamic batcher answers a memory question. It finds how many examples
of a shape fit one forward and backward pass. The optimizer answers a
statistical question. How many tables contribute to the average gradient
before one step?

The rising rehearsal used a target of 64. A large microbatch could exceed
it. A small one accumulated gradients until reaching the target. Each
specialist also flushed whatever remained at the end of each scheduled
window to leave no pending gradients at a checkpoint. This final step
could be much smaller than intended.

## Read the evidence

At 649,818 processed tables, the regression specialist applied gradients
for 431 tables. Its pre-clip norm was 0.0997. Other classification
microbatches ran in between. At 649,879 the regressor applied four
tables to finish its part of that window. The norm reached 2.6868,
above its running limit of 0.7912. The loss of 0.1133 stayed below its
limit of 0.1638. The flag was isolated, so the watch allowed training
to continue.

This is a reason to check batch size on an alarm. The association cannot
establish the cause of the spike. The tables, gradients and model weights
also differed between the two steps.

A replay of every microbatch found 113 undersized final updates in
the rising run, including 29 with fewer than 16 tables. Two of the
15 updates that raised an alarm were undersized. In the control, 22
of 6,664 updates fell short of that run's targets of 32, 32 and 16.
Two of those raised an alarm.

| Rising stage | Applied tables | Actual updates | Below 64 | Below 16 | Updates after merging | New range in tables |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 900,000 | 5,356 | 19 | 2 | 5,337 | 64–1,143 |
| B | 70,000 | 688 | 48 | 12 | 640 | 64–524 |
| C | 30,000 | 354 | 46 | 15 | 308 | 64–339 |

One calculation replayed the saved group sizes in their actual
order. A separate replay ran the new decision function with the
frozen inventory and matched every decision. The rule would reduce
the total from 6,398 to 6,285 updates on the same million tables.
It does not cap oversized batches. Large updates still need their
own stability checks.

## Merge the short final step without moving any inputs

The next experiment can use an optional [inventory-aware
window](../../../../scripts/rehearsal/next_run/schedule.py). The input
[plan](../../../../scripts/graph_supply/session_inventory.py) supplies
the cumulative table count for each specialist at each checkpoint.
The calculation only needs those counts and the size of the next
microbatch. It never uses features, labels or development feedback.

1. Compute how many tables of this specialist will remain in the current
   checkpoint window **after** the incoming microbatch.
2. Refuse a negative remainder or an inconsistent last-batch signal
   before evaluating the objective.
3. At zero, step. Otherwise step only if at least 64 have accumulated and
   at least 64 will remain. When fewer remain, keep the current gradients.
4. Multiply each microbatch mean loss by its table count before backward.
   Divide the accumulated gradient once by the combined table count,
   measure its norm, clip and test the original alarms. Read the learning
   rate at the combined applied count. Take one optimizer step.

In the example, the new rule would wait for all 435 tables. It needs no
extra inputs on the GPU and no saved computation graphs from earlier
microbatches. If a specialist has fewer tables in the entire window than
its target, it must still flush once at the end. Every actual window in
this experiment had enough tables.

The optional rule changes optimizer steps and hence the trajectory.
It has a separate checkpoint identity. Neither rehearsal used it.
For a **new** experiment, pass the same verified stage inventory to the
specialist and session. The default retains the historical rule.

```python
window = schedule.create(
    stage,
    head,
    inventory.goal(head),
    device=device,
    profile="medium",
    rising=True,
    inventory=inventory,
)
```

[CPU tests](../../../../tests/generation/test_rehearsal_final_accumulation.py)
check gradient weighting, learning rates, the raw monitor, both specialists,
all three stages and the identity change. Counting steps in a replay
cannot tell us what the new gradients or validation scores will be.
