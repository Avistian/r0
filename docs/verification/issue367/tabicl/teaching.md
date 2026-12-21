# Teach the mixture experiment

The [paired calculation](course/paired_changes.py) reconstructs gains
and leads using two anonymized CSVs and Python. See the [classroom
instructions](course/architecture.md#replay-the-lesson) for the
experiment and the optional bootstrap replay.

The [architecture lab](course/architecture.md) adds a 75-minute class to
the same offline reader. Give out the [worksheet](course/architecture-worksheet.md)
before revealing the results. Students trace four attention layouts,
diagnose a collapsed regressor, count distinct inputs and decide which
model to retain under a fixed training budget. The worked solution
includes the cases where a single dataset changes the ranking.
Follow it with the [20-minute validation exercise](course/validation.md).
Use the six saved learning curves and simulate a worsening run. The
learner, the monitor and the final exam have different data access.
Close with the [15-minute continuation](course/continuation.md).
Students audit a rejected draw, count how many new problems reached
each model and test whether a challenger gained ground by 15k.
The complete architecture sequence takes 110 minutes.

The [45-minute follow-up](course/context-lesson.md) asks what a small
positive change means for a training decision. It starts with the
selected model, fixes the supervised questions, and varies how many
labeled rows the transformer can use. Have students write down the
minimum useful change before revealing the [results](context-training-results.md). Ask why an
interval above zero might still leave the original model in place.

Build the nine-page follow-up from the repository root with NumPy.
Choose an unused path and open the resulting file offline. The controls
change the training window, validation curve, decision, minority cases
and worked examples. Print to PDF to retain the selected settings.

```bash
DOC=docs/verification/issue367/tabicl
python "$DOC/context_book.py" --out context-study.html
```

## Prepare a two-part class

The [instructor guide](course/instructor.md) includes a teaching plan,
worked numerical examples and a 20-point marking guide. Keep both
solutions and the interactive report with the instructor until the
corresponding decision has been recorded. The [selection exercise](course/assignment.md)
and [evaluation exercise](course/evaluation.md) take 105 minutes in total.

An optional [first batch exercise](batch-exercise.md) lets students
inspect a full optimizer update for seed 36701 before they choose
a recipe. Use the same condition for the examples, the
[training records](paired-stream.md) and the predictor. Have students
locate the second visit to one table, verify which rows changed and
predict the query labels before opening the answer key. Ask why even
a perfect score here would leave transfer to real datasets uncertain.

The [source and task exercise](training-weights.md) follows the loss
calculation in a real update. Ask students to predict the graph share
of each task before opening the table. Use the anonymous batch codes
to contrast draw probabilities with loss weights over a full run.

For a [supply exercise](scale-stock.md), show only the 51 inventory
rows at first. Ask how many fresh tables a second draw needs. Revisit
the answer after enforcing the two quality limits. For a separate
[decision-boundary exercise](context-cutoffs.md), ask students to set
the cutoff from 227 held-back majority scores and explain why the
next sample need not achieve exactly the same false alarm rate.

## Choose the extra training pair in class

Give students [the 30-minute assignment](course/assignment.md) and
`candidates.jsonl` first. The [exercise builder](course_proposal.py)
checks the original 72 recipes and removes the scores, decisions and
training indexes. Students choose a recipe, justify it and predict how
it will transfer before seeing any real-data result. The supplied
script and notebook are worked solutions. Distribute them after the vote.

```sh
DOC=docs/verification/issue367/tabicl
python "$DOC/course_proposal.py" --out selection-lab \
  --seal 85e8a6d27ebeb638f5df27b9c85ebafa9f2060d627891fecc5d037d17f458611
(cd selection-lab && python -I proposal.py)
```

The solutions use the Python standard library. The builder uses the
project environment. The two decisions serve different purposes. This
exercise spends the last training slot using synthetic evidence. The
second exercise uses paired model errors to choose a training population.

## Choose the next training population

The [anonymous error matrix](outcomes/errors.csv) contains one row
per dataset. The [local scoring script](matched_scores.py) checked
all six recipes and both seeds against the original targets and
checkpoints. Students can repeat the entire decision from the matrix
alone. Use a new destination for each command.

```bash
set -euo pipefail
DOC=docs/verification/issue367/tabicl
sha=365e7e6b586561622ab809a1c82cf9503c5a553a8592217fc77621563569c759
python "$DOC/course_lab.py" --errors "$DOC/outcomes/errors.csv" --sha256 "$sha" --out evaluation-lab
(cd evaluation-lab && python -I course_replay.py errors.csv --sha256 "$sha")
(cd evaluation-lab && python -I workshop.py)
```

Give students [the 75-minute assignment](course/evaluation.md) and
`evaluation-lab/errors.csv`. The [worked notebook](course_lab.py)
includes the five calculations, the 15 paired comparisons, task
exclusions and the sensitivity checks. The [independent script](course_replay.py)
computes the same decision directly from the error matrix with NumPy.
Both programs run on CPU without weights, local dataset files or
network access.

After the vote, compare [the original decision](matched-results.md)
with the [numerical precision check](precision.md). Then ask students
to predict whether changing the inputs to the random seed could change
the answer. The [second draw](context-replay.md) is a follow-up on the
same bank. Discuss why fresh development data would test a different
question.

## Walk through the training experiment

The [55-minute systems lab](course/optimization.md) covers the path from
graph generation and distribution checks to GPU memory, throughput,
recovery and budget decisions. Open the **Measure training speed** link
in the course reader. The eight sections use local CSVs with verified
digests and work offline. The lab separates the timed A100 result from
the paced generator tests and from the cost estimates.

The [course reader](course_book.py) follows a prediction, the training
schedule, the synthetic search, the six-way decision, the training
repeat, the systems measurement and the architecture comparison.
The architecture study reuses the 48 development datasets.
It includes 18 worked examples from the exported control checkpoint, a score
calculator, and a printable version. Build it from the committed aggregate
records and synthetic examples. Open the output locally.

```sh
DOC=docs/verification/issue367/tabicl
python "$DOC/course_book.py" --catalog "$DOC/recipe-catalog" \
  --seal 85e8a6d27ebeb638f5df27b9c85ebafa9f2060d627891fecc5d037d17f458611 \
  --coverage "$DOC" --histories "$DOC" --outcomes "$DOC/outcomes" \
  --study-digest 202cf6d946a36d8e61209859a731640c0a1221ffad03d9ca293b70eeb6f53dca \
  --followup "$DOC/context-catalog" \
  --context-digest 015f469fc80a6faf420fac70d8de272277eb6e64ae3dda25df0866d51894e361 \
  --repeat-digest 4ac4d32e8554bc2c87f322df720266a39dc73f650b34ee7c6ea56d58a7b44be2 \
  --out training-mixtures.html
```

To reproduce the examples, extract the control's seed A inference archive
in a fresh directory, check the archive digest, and point `WEIGHTS` to it.
Run the following command using the project environment. It checks every
listed file, then compares running each query alone and in a group.

```sh
DOC=docs/verification/issue367/tabicl
PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/scripts/mixture367" python -B \
  "$DOC/course_example.py" --weights "$WEIGHTS" \
  --report "$DOC/paper-v2-10000-a-learning-10000.json" --out lesson.json
cmp "$DOC/lesson-v2-10000-a.json" lesson.json
```

The exact byte comparison is for a replay with the same CPU and numerical
environment. An environment change can affect floating-point results.
