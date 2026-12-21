# Instructor follow-up · Should we change the architecture at 15k?

**15 minutes.** Use the last five questions of the [worksheet](architecture-worksheet.md).
Start on **Decide** at 10k. Give each team two votes. The first is for
the model they expect will score highest. The second is for the model
they can justify promoting. Ask what could make those votes differ.
Open **Did the extra 5,000 updates change the choice?** in the [offline
reader](../teaching.md) only after they have written a promotion rule.

## Minutes 0–4 · Count what is genuinely new

Imagine a teacher hands you two exams generated from the same
spreadsheet. One copy has a different answer key. The two files have
different hashes. Students who studied the first spreadsheet can
still recognize the second.

The candidate archive had 5,959 identical episode files but 6,654
identical underlying source digests out of 10,000. That left **695**
familiar problems that a file check alone missed. The experiment
discarded that candidate archive. It reused the policy that selected
the first population, excluded all the physical sources in that
population and admitted a new set after checking its composition.

| Count | Unit | Why this number matters |
|---:|---|---|
| 10,000 | New synthetic sources | Each selected problem has a different physical source digest. |
| 20,000 | New training views | Each source gives two disjoint draws of 768 labeled rows and 256 queries. |
| 5,000 | Extra updates per model and seed | Four views contribute to each step. |
| 120,000 | View exposures across six runs | Two seed orders and three architectures see the same inventory. |
| 60,000 | Distinct views over both phases | The 40,000 original views add to the 20,000 new ones. |

**Two denominators.** The binary generator attempted 35,309 proposals
for 3,008 requests. Of those proposals, 3,005 passed the checks. The
proposal acceptance rate is 8.51%. Each request permits up to 128
attempts, so the request success rate is 99.90%. The three exhausted
requests remain in the record. These rates are measured on the
supplement. Applying them to every family would give a misleading
estimate of production cost.

**Try to disprove the word “same.”** The family and label quotas
matched across 51 groups. Wide binary problems increased from 336 to
665. Wide multiclass fell from 247 to 23, regression from 278 to 62.
All three architectures still faced the same problems for each seed.
A comparison across time also includes new problems and a fresh
optimizer. More training is only one part of that change.

## Minutes 4–9 · Follow the weights and pair the differences

The opening state of each model had to reproduce its own 10k predictions.
The original learning rate had decayed to 0.0000001. The next block
kept the weights, cleared the optimizer moments and warmed up for 50
updates to 0.0001 before the final cosine decay. A restart after a
worker timeout is different. That restart must recover the optimizer,
cursor, random streams and review history as well as the weights.

Write four scores on the board. Ask two students to compute the
change in lead independently, one across rows and one down columns.

```text
Change in lead = (challenger at 15k − A at 15k) − (challenger at 10k − A at 10k)
               = (challenger at 15k − challenger at 10k) − (A at 15k − A at 10k)
```

Keep a given dataset and both seeds together throughout. Within each
task average the paired differences. Then give binary, multiclass and
regression a third each. Pooling 48 datasets directly would give binary
29 votes and multiclass seven. The two estimators answer different
questions.

| Model | At 10k | At 15k | Gain | Lead at 10k | Lead at 15k | Change in lead |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.338739 | 0.344447 | +0.005708 | — | — | — |
| B | 0.339833 | 0.342469 | +0.002637 | +0.001093 | −0.001978 | −0.003071 |
| C1 | 0.341071 | 0.345184 | +0.004114 | +0.002331 | +0.000737 | −0.001594 |

We rounded each entry after computing it. For C1, subtract 0.002331
from 0.000737. Now subtract 0.005708 from 0.004114. Both give
**−0.001594**. C1 learned during the extra block. A gained more.
The paired 95% interval for C1's change in lead runs from −0.003854
to +0.000489. A small increase in the true lead is still plausible.

## Minutes 9–12 · Can one dataset change our decision?

Choose C1, then **Try omitting one dataset**. Ask students to predict
how much the lead could change. Dataset 3 is one of only seven
multiclass datasets. It has weight 1/21, while each of the 29 binary
datasets has weight 1/87. Compute the influence by hand.

1. On dataset 3 the mean across seeds for C1 was 0.860771 and for
   A it was 0.784866. C1 gained **0.075905** on that one dataset.
2. On multiclass as a whole C1 led by **0.002659**. Multiply by
   seven, subtract 0.075905 and divide by six. The other six
   datasets give a mean difference of **−0.009549**.
3. Keep the binary difference (+0.000933) and regression difference
   (−0.001380) fixed. Average the three task differences again.
   C1 now trails by **0.00333**. Restoring dataset 3 and omitting
   dataset 46 instead gives C1 a lead of **0.00220**.

**Why keep dataset 3?** We chose the panel and its weights in
advance. Deleting a dataset that changes the outcome would make the
definition of success depend on the result. The exercise measures
sensitivity. Restore all 48 before deciding.

Both challengers passed the memory and worst-task requirements.
Neither gained 0.01, improved on both seeds or had a positive
adjusted lower bound. C1's seed leads were +0.00257 and −0.00109.
Its adjusted interval spans −0.00643 to +0.01274. A result above
the promotion margin is still possible. **Keep A.** A student who
nominates C1 to test a speed hypothesis should state what timing
evidence would support adopting it.

**One more trap.** A can beat the constant on binary probability
error and still miss most rare cases. On the 16 imbalanced datasets
it found about 15 of every 100 minority examples at the default
cutoff, with fewer than one false alarm per 100 negatives. The
context cutoff found about 83 per 100 positives and raised about
41 false alarms per 100 negatives. Ask students which types of
mistakes cost more in a specific application. A deployment needs a
decision policy and new calibration data.

## Minutes 12–15 · Explain a time and a cost

Select **C1 · Latent rows** with **Classification** in the final
hardware table. At 60,000 × 512 the timed update took **6.753 s** and
used **34.28 GiB**. A took 8.303 s and the same peak to two decimals.
C1 reduces interactions within a row. Its dense attention over the
examples still grows with the number of labeled rows. This timing used
one random table after warmup. It says nothing about accuracy on a
60,000-row real dataset.

Now set the synthetic monitor to 60,000 rows. Each point in that
bucket covers two examples per task, each with eight features.
This is a retention check on familiar types of problems. A healthy
point does not prove that the generator is supplying the intended
mixture. The controller tests the task mean across four heights. The
full-size engineering measurement uses a different input and asks how
much memory and time an update needs.

**Try a counterexample.** The two C1 workers processed the same set of
20,000 views in different orders on the same GPU model. The median
update after step 100 took 155.81 ms on one and 242.95 ms on the
other. A method that enrolled only one worker per design could confuse
worker conditions with an architecture effect. For speed, put all
models on a common workload and device, rotate the order and repeat.
For quality, keep the same examples and compare complete seed pairs.

**Count the clocks.** Across six workers, the synthetic checks took
146.96 / 6,988.32 = **2.10%** of total worker time. The fast development
checks ran locally while those GPUs were idle or already released.
The live service could incur additional handoff and review time.
Use the [timing records](../../../issue35/review-timing.md) to discuss
how many datasets really reach each context limit.

**Test the budget claim.** The modeled rate on these workers is
$0.00085268 per second. Divide the cost of 50 million worker-seconds
by $1,250 to obtain **34.11 views per second**. At $900 the requirement
rises to **47.37**. Even the fastest worker here delivered only **22.77**
on average. It consumed cached 1,024-row views and used four sequential
forwards per joint update. A 50-million-view curriculum needs its own
end-to-end run with the actual mix of sizes, CPU cost, feeder wait,
validation and checkpoint overhead.

## Optional calculation

Run the [student script](paired_changes.py) with the
[10k errors](../../../issue35/medium/errors-10000.csv) and
[15k errors](../../../issue35/extended/errors-5000.csv). The 5,000
in the second filename counts updates since the restart at 10k.
The first command in the evidence guide works with standard Python.
Use the two files from the same package and add `--intervals` if
NumPy is installed. Students should be able to reproduce both
challenger leads from the two tables alone. Health, memory,
provenance and cost require the additional evidence.

**Optional ranking check.** Give two minority examples scores of
0.9 and 0.5. Give two majority examples scores of 0.5 and 0.2.
The first minority example outranks two negatives. The second wins
one comparison and ties the other. That gives ROC AUC of
(2 + 1 + 0.5) / 4 = **0.875**. Average precision credits half the
recall at precision 1, then half at precision 2/3 when both 0.5
examples enter together. The result is **5/6**. Neither measure tells
us what a false alarm costs. See the [independent calculation](../../../issue35/score_audit.py)
for how to handle ties in real predictions.

**Mark out of ten.** Give two points each for counting the inputs,
identifying the hidden shift, calculating the change in lead, applying
the complete decision rule and bounding what the timings can prove.
A high score requires explaining why the winning mean and the
architecture worth promoting can differ.
