# Teach the mixture experiment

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
