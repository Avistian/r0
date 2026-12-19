# Instructor guide for the longer context experiment

Follow the [reader instructions](../teaching.md) and open the HTML
locally. Print the default view to PDF for a nine-page handout.
This lesson follows the original mixture experiment and can stand alone.

## Learning goals

Students should be able to design a paired training experiment,
distinguish the effect of more labels from more optimizer steps,
calculate a task-balanced score, and explain what a comparison can
establish after development data have been reused.

## A 45-minute class

| Minutes | Activity | Evidence to ask for |
|---|---|---|
| 0–5 | Give out the question and decision rule below before opening the reader. | A prediction in writing and a minimum useful gain |
| 5–12 | Open page 2. Choose query window 4 with 1,536 labels. | Mark each visible partition and each withheld answer |
| 12–20 | On page 3, switch training seed and task and inspect step zero and step 2,500. | One reason to distrust the synthetic ranking alone |
| 20–28 | On page 4, compare Fixed with Start and Varied with Fixed. | A decision that uses the effect size and uncertainty |
| 28–36 | On pages 5–6, compare default decisions, fixed review slots and held-back cutoffs. | Which question each test answers |
| 36–42 | On pages 7–8, inspect the calibration bound and alternative inputs. | One proposal that the evidence rules out |
| 42–45 | On page 9, select a dataset and work through one score. | A next experiment with a control and a refusal condition |

### Give students this prompt first

You have the final weights of a model trained on 10,000 synthetic
tables. Each table had four views of 768 labeled rows and 256 queries.
You can train for another 2,500 updates with four tables per batch.
Many development datasets supply 3,072 labels. Should the model see
more labels per task while learning? Write a design that keeps each
question and each supervised answer identical across schedules.

For this study, require a mean improvement of .005, a gain on both
seeds, no task drop greater than .02, and a paired interval above zero.
Use a 95% interval for Varied minus Fixed. Two additional comparisons
with the starting weights each use a 97.5% interval. Predict what result
would justify promoting a different reference model.

## Worked answers

1. **Partitioning.** The longer view takes the labels of windows 4 and 1
   in original row order. It retains the 256 questions in window 4.
   No target from any query window can become a context label. Only
   after the forward pass does the loss use the 256 supervised answers.
2. **Exposure.** Both conditions use 2,500 × 4 × 256 = 2,560,000 targets.
   Fixed reads 7.68 million labeled positions. Varied reads 15.36 million.
   The comparison controls targets and updates. More labeled rows
   also change the computation required.
3. **Transfer.** Fixed finished slightly higher on the 768-label synthetic
   monitor. Varied scored .35374 on the development panel against
   .34974 for Fixed. The monitor alone would have put them in the
   opposite order. Neither comparison is an independent final test.
4. **Decision.** The mean difference of +.00400 has a 95% interval
   from +.00121 to +.00667. Both seeds improved. The lower endpoint
   gives evidence of a benefit on this panel. The estimated gain
   falls short of .005. Retain the 10,000-update reference. Do not
   claim the true benefit is smaller than .005.
5. **Ranking.** At the default cutoff, Varied found 16.77% of the
   minority cases. At the same review capacity as other predictors,
   it found 40.37% against 47.41% for released TabICLv2. A more generous
   cutoff alone cannot explain the difference at a fixed number of
   places. For 499 held-back majority cases, use the fifth highest
   minority score and require a strict exceedance.
6. **Calibration.** The bound uses the answer key. Even this favorable
   monotone fit on the starting model leaves a gap. It cannot serve as
   a deployable transform. The bound leaves room for better ranking,
   features and learning. It says nothing about every possible change
   to the joint multiclass probabilities.
7. **Score.** With constant loss .6 and model loss .3 the score is
   (.6 − .3) / (.6 + .3) = 1/3. Do this for each dataset before
   averaging within task. Each multiclass dataset carries more weight
   than each binary dataset because the group sizes are 7 and 29.
8. **Next experiment.** Use starting weights from the same two seeds,
   preserve the task order and exposure, and replace repeated training
   problems with disjoint synthetic problems. Reject a bank with reused
   sources or failed quality limits. Report any remaining shift in
   task difficulty even after matching counts.

## Reproduce the numbers offline

Use Python 3.12 with NumPy installed and run these commands from the
[study directory](../). Choose a new output name when rebuilding.

```bash
python context_results.py
python context_ranking.py
python context_cutoffs.py
python context_trajectory.py
python view_comparisons.py
python scale_stock.py
python context_book.py --out Rebuilt.html
```

The first two commands reconstruct the paired comparison and minority
rankings. The following commands replay the cutoff exercise, learning
curves, alternative inputs and supply arithmetic. The last rebuilds
the reader without model weights, provider access or original datasets.
The included measurements allow a numerical audit. Reproducing model
training and the private scoring pass requires the original inputs and
the project environment.

Read the [results](../context-training-results.md) for the test
design and full interpretation. The [training logs](../context-history.md),
[threshold check](../context-cutoffs.md), [calibration bound](../context-calibration.md)
and [alternative inputs](../single-views.md) cover the other exercises.
