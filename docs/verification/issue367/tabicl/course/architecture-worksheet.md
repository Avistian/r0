# Which tabular transformer would you scale?

Work in teams of three. One person designs the experiment, another
tries to disprove its conclusion and the third records the decision.
Rotate at the start of each section. A calculator is enough.

## Round 1 · Commit to a test before opening the reader

**What the learner sees.** A synthetic house-price problem contains
768 labeled rows and 256 unlabeled rows. Predictions can depend on all
labeled rows and the features of the current query. Each prediction
must stay the same if someone replaces the other queries.

1. Draw what a query can read at the column, row and whole-table stages.
   Mark the point at which bedrooms can first interact with a different
   feature. Consider both the input feature groups and later attention.
2. At 512 features, one row layer updates 516 states using all 516 keys.
   A proposed layer updates 16 states using all 528 keys. Count the
   attention pairs in each. Predict one task where the second design
   might lose accuracy. What would you measure beyond the pair count?
3. A second design alternates column and row attention. A third
   compresses the labeled rows after one direct lookup. Which might
   lose a rare counterexample? Propose a way to check.
4. Choose one stopping rule for a training run whose loss keeps falling.
   Write down what the model should do if the features stay fixed and
   the 768 context prices are shuffled.

**Record** the risk, the test and a minimum worthwhile gain. Keep your
original notes after viewing the results.

## Round 2 · Diagnose training and count examples

Open the course reader at **Layouts**. Stop before section 5.

1. In section 2, inspect A under seed 36701 and B under seed 36702.
   Write down the original error, shuffled error and prediction spread.
   What decision would you make if you saw only the loss?
2. In section 3, calculate how much each repair beats the constant
   and shuffled predictors on regression. Check classification as
   well. What training change can you defend? What causal claim would
   require an additional comparison?
3. In section 4, count distinct views and physical sources for one run,
   two seeds and three layouts with both seeds. Explain how every view
   could be distinct while some queries still match a labeled row.
4. A production trial delivered 120,000 tables. Of those, 7,800 were
   Equal-weight and 21,143 were additional draws from a fitted graph.
   In a 50 million position schedule, stage A uses 49,057,200 positions.
   B and C use only fresh graph fits. Estimate all three counts if
   stage A has the same rates. List two limits on this extrapolation.

## Round 3 · Decide with paired evidence

A challenge must improve task-balanced Skill by at least 0.01, lose no
more than 0.02 on any task and stay within 64 GiB at 10,240 × 512.
The constant predictor uses labeled rows only. Skill equals
`(constant error − model error) / (constant error + model error)`.

1. One multiclass dataset has constant error 0.38250278. A produces
   errors 0.04346512 and 0.06480417 across two seeds. C1 produces
   0.02381409 and 0.03968607. Compute the two Skill differences and
   their mean. At what point is it safe to average?
2. Open section 5. Compare the small and medium panels. Under the
   10,000-update setting, omit the most influential dataset. Record
   the effect with and without it. Restore the complete panel.
   How does this affect your confidence in the ranking?
3. Compare training duration and layout using the two checkpoints of
   the same medium model. Could the development interval guarantee a
   similar gain on a new training seed?
4. In section 6, compute expected false alarms per 1,000 actual negatives
   and true alerts per 100 actual positives under each cutoff for A.
   Decide which additional data would let you choose a cutoff.
5. The training machine has an 80 GB A100. Is the fastest measured update
   also the one that uses the highest fraction of peak arithmetic? From
   the billing example, calculate how much of the gross allowance can be
   used for a continuation right after the 10k run.

**Submit** a one-page recommendation. Include the layout to keep, the
largest uncertainty, one matched follow-up experiment, one engineering
risk and a condition that would make you stop. Label any forecast
clearly and report the evidence against your own preferred design.

## Follow-up · Would you stop this run?

Open **How soon would we notice another collapse?** Pick one of the
six recorded runs. Work independently for three minutes before
comparing answers.

1. Reconstruct the 10k loss from the three relative losses. Why would
   an average of raw log loss and RMSE change if housing prices were
   reported in thousands of dollars?
2. Record the streak, best update and decision after two simulated
   rises. Change the scenario to put a tie between increases. Does
   the rule still stop? Is returning to the best snapshot an exact
   training resume?
3. Draw the data boundary. Mark the 256 synthetic problems, the 96
   shuffled-label checks, the nine-dataset fast slice, the full 48
   development datasets, D16 and #25. Which metrics or inputs may
   reach the training process?
4. Select stage C. How many datasets actually use 60,000 context
   rows? What claim about regression would the panel fail to support?
5. A team reports 1% review overhead. Identify the numerator and
   denominator you would need to verify that claim. State how you
   would count a local review after the accelerator has shut down.

## Follow-up · Do the extra 5,000 updates change your choice?

Start with the 10k decision. Write down what evidence would make you
change it, then open **Did the extra 5,000 updates change the choice?**

1. Why did checking the episode files miss 695 reused sources? Count
   fresh sources, new training views and total exposures in the last
   block. Which count should you use to describe diversity?
2. A new binary proposal passes only 8.5% of the time. How can almost
   every request succeed? Find a change in the distribution of tables
   with more than 64 features that a total count would hide.
3. Pick one challenger. Subtract its 10k lead over A from its 15k
   lead. Verify the answer by subtracting A’s gain from its gain.
   Which of those numbers would support changing architectures?
4. Which gates did the challenger pass? Omit the most influential
   dataset. Explain what happens to the ranking and whether this
   experiment establishes the same result on future datasets.
5. Find the longest synthetic check and one 512-feature timing.
   Which measures retention, and which measures cost? Report the
   fraction of worker time used for synthetic review and one reason
   the 50-million-table budget cannot be inferred from that fraction.
