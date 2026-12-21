# Instructor guide • Choosing synthetic data for a tabular transformer

After the mixture decision, run the [systems lab](optimization.md).
The reader includes all eight sections and the full-width CPU profiles.
Use it to check whether the selected population can reach the learner
at the intended training rate without changing its composition.

Next, run the [architecture lab](architecture.md). Reserve 75 minutes.
Give students the [separate worksheet](architecture-worksheet.md)
before opening the reader at **Layouts**. Have one group explain why a
lower loss could mean a worse model. Have another check whether a
faster attention block gives enough evidence to change the reference.
Then try the [20-minute monitoring exercise](validation.md) and
the [15-minute follow-up](continuation.md). Record the initial
decision before revealing the new endpoint. Allow 110 minutes to
teach all three parts of the architecture lab.

**Two practical sessions, 30 and 75 minutes.** Students should know how
to read NumPy arrays and calculate an average. No model training or
network access is needed for either exercise.

## Before class

Keep the report and worked solutions private until the class has
recorded its choices. Distribute the selection handout first. Its
72 records contain synthetic summaries only. Give out the evaluation
handout once every group has committed to training a single challenger.
The names in the second handout identify the actual candidates.

In a group of three, assign a researcher to propose a recipe, a reviewer
to check comparability and a recorder to write the decision and what
would disprove it. Switch roles for the second session.

## Opening question

*If a synthetic dataset looks real, what would persuade you that
pretraining on it helps?*

Draw a table with three columns headed **coverage**, **learning** and
**transfer**. Ask students to place each piece of evidence in a column.
Use the same table again after the vote.

| Evidence | What it can establish | A question still open |
|---|---|---|
| A reference task has close synthetic neighbors | Coverage in a chosen representation | Can the learner exploit those tasks? |
| Predictions improve over training on fixed synthetic monitors | Learning under this schedule | Will the gains transfer to different mechanisms? |
| Scores improve on real development tasks | Transfer to these tasks | Will the recipe hold up on new datasets, draws or architectures? |

## Session one • Spend the final training slot

**Minute 5.** Ask for the number of tasks with missing inputs. Students
often report 600 because they saw a 6% mask policy. In the first two
records, the 6% and 28% policies produced 376 and 1,769 extra masks,
while 1,011 and 2,398 selected tables had missing inputs. The denominator
for mask assignment is the set of eligible sources before selection.

**Minute 13.** All 72 recipes pass. Ask whether this proves the filter
works. Change one otherwise eligible record to 799 missing tables and
then to 800. The first must fail. The second just meets the minimum.
The point is to test the rule at its boundary. Do not edit the original
candidate file.

**Minute 25.** Three matches in eight tasks and a draw of three give
56 equally likely samples. Ten miss all matches. The probability of
at least one match is 46/56, about .82143. Adding three single-draw
probabilities would count some outcomes more than once.

| Selected recipe | Score |
|---|---:|
| `g35-native-b1-h0-m6` | .7567189 |
| `g35-native-b1-h1-m6` | .7534978 |
| Margin | .0032211 |

The first uses 3,500 new graphs, 1,946 Native, 1,953 History, 1,952
Nine-wide and 649 Equal-weight tables. The last name is a source bank.
The old four-source control assigns 25% to each bank.

Removing breadth changes the selection to `g35-native-b0-h0-m6`.
Omitting joint coverage favors `g35-native-b1-h1-m6`. Dropping mean
shape coverage favors `g50-native-b1-h0-m6`. A good answer explains
why the score is sensitive before discussing what the model might do.

**Minute 30.** Collect a signed choice and expected failure mode.
If a team chose a different recipe, keep the disagreement visible.
Only one of these 72 candidates earned a pair of training runs. An
untrained candidate's real-data score remains unknown.

## Session two • Choose a recipe from paired errors

**Minute 10.** The two Brier losses are .08 and .50. Relative reduction
is .84 and symmetric skill is .42/.58, about .72414. Higher skill is
better. Explain that .72414 is neither classification accuracy nor the
fraction of datasets won.

**Minute 25.** Record the largest discrepancy between scoring first
and averaging errors first. Every student must be able to point to
the two original errors and the shared baseline on that row. You
cannot recover ensemble error from these columns. Two predictors
with the same aggregate loss might make mistakes on the same examples
or on different ones.

**Minute 40.** Count the effective weight of one dataset. With equal
task weights, one multiclass dataset receives 1/21 and one binary
dataset 1/87. Their ratio is 29/7. Equal dataset weighting assigns
1/48 to each. Neither choice fixes a small sample. Each expresses
a different intended population.

Open the evaluation mix exercise in the study after everyone has written
down a choice. Move the control halfway from equal task weights to equal
dataset weights. Ask the class to reproduce a single row from the two
columns of means in section 3, then to explain what stayed fixed. The
task guard still checks each task separately. The primary decision stays
fixed even if a different recipe leads under this exercise.

**Minute 60.** Have a group explain a single resample using labels
on paper. If a binary dataset is drawn twice, its two seed scores
for all six recipes must occur twice. The pairwise difference is
formed inside the same resample. Ask why independent draws for each
model would discard information.

**Minute 75.** The answer must contain three statements. Which recipe
leads? Which passes the task rule and should be used for further work?
Does it clear both seeds and all adjusted intervals? The worked notebook
shows every comparison and the independent script reproduces the choice.
With two seeds on the same corrected population, uncertainty about fresh
generator draws remains unmeasured.

## Debrief

Return to the three columns. Use the actual graph-only comparison to
challenge a tempting conclusion. Replacing the whole control with new
graphs gained .01068 on fresh tasks from that same generator, lost
.03422 on different synthetic mechanisms and lost .01127 on real
development datasets. These panels answer different questions.

Ask one group to defend the binary improvement of .00229. Have another
group decompose that gain. On the 29 binary tasks the more common class
contributed +.01059 and the minority class contributed −.00829. The components are rounded
separately. On the 11 tasks combining categories and imbalance the total
change was −.00670. Ask what each team would measure before recommending
this model to someone who cares about rare events.

Finally, ask students for the next *controlled* experiment. A sensible
answer keeps the learner, update schedule, evaluation and aggregate
recipe fixed while drawing new underlying training tables. Changing
the architecture at the same time leaves a different question.

## Marking guide

| Points | Evidence |
|---:|---|
| 4 | Applies eligibility, recovers the first two synthetic scores and explains a change of rank under new weights |
| 4 | Uses the correct score, averaging order and references |
| 4 | Computes 15 paired contrasts and both intervals per contrast |
| 4 | Applies the task rule, seed check and simultaneous bounds and reports sensitivity |
| 4 | Explains a transfer failure and proposes a falsifiable follow-up with fresh data |

Award credit for an interpretation only when it names a comparison,
gives the direction of the effect and states the population it covers.
A provisional recommendation can earn full marks.
