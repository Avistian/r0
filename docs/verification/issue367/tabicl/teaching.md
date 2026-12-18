# Teach the mixture experiment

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

After all six conditions finish, create the error matrix with
[the scoring script](matched_scores.py). It checks local predictions
against the corresponding targets and checkpoints. Only aggregate
errors for anonymous dataset numbers are used for the class. Use a
new destination for each command.

```bash
set -euo pipefail
DOC=docs/verification/issue367/tabicl
sha=$(python - "$OUT/matched-scores.json" <<'PY'
import json
import sys
with open(sys.argv[1]) as f:
    print(json.load(f)["errors_sha256"])
PY
)
python "$DOC/course_lab.py" --errors "$OUT/matched-scores.csv" --sha256 "$sha" --out evaluation-lab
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

## Walk through the training experiment

The [course reader](course_book.py) walks through a prediction, the training
schedule, the first six comparisons and the design of the next experiment.
It includes 18 worked examples from the exported control checkpoint, a score
calculator, and a printable version. Build it from the committed aggregate
records and synthetic examples. Open the output locally.

```sh
python docs/verification/issue367/tabicl/course_book.py --out training-mixtures.html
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
