# From the private evaluation to a lesson students can rerun

The [development protocol](matched-plan.md) fixes the choice before
opening the corrected scores. The [coverage exercise](matched-search.md)
addresses a different question. It chooses one recipe to train, using
only synthetic data. Preserve both records.

## Instructor workflow

Use the [replay environment](replay-windows.md). Keep the 48 development
tables, raw query records and provider reservations outside the course
bundle. All deployment and confirmation decisions are separate from
this development comparison.

### 1. Freeze the search

Follow [the input guide](matched-inputs.md) and [the recipe search](matched-search.md).
Record the SHA-256 of `frozen/sealed.json` as `SEAL` before reading any
results from the new mixtures. Run `matched_catalog.py` to export nine
plain-text groups of eight rows. They reconstruct the exact ordered
grid. Verify every archive, trained schedule, checkpoint and query
report using the attached source and experiment digests. For a restart
at step zero, also see [the numerical check](initial-restart.md).

### 2. Verify predictions locally

Once the 10,000-update runs finish, use the same local dataset folder,
panel hash, class orders and split identities throughout. Recompute the
paired losses with [matched_scores.py](matched_scores.py). Each output
path must be new.

```sh
DOC=docs/verification/issue367/tabicl
OUT=outputs/issue367-tabicl/identity
BASE=outputs/issue367-tabicl/context-length
export PYTHONPATH="$PWD/scripts/mixture366:$DOC:$PWD/scripts:$PWD/src"

python -P "$DOC/matched_scores.py" --root "$OUT" --seal "$SEAL" \
  --tables "$TABLES" --reference "$BASE/reference.json" \
  --out "$OUT/matched-scores.json" --errors "$OUT/matched-scores.csv"
STUDY=$(sha256sum "$OUT/matched-scores.json" | cut -d ' ' -f1)
sha256sum "$OUT/matched-scores.csv"
```

The CSV has 48 rows in panel order. It retains a row number and a task
name. The other fields are aggregate errors on that dataset. It
contains no real examples, original identifiers, targets, predictions
or query identifiers. Each classifier error is the average squared
distance between the probability vector and the one-hot target.
Each regression error is the root mean squared error in the original
target units. Compare errors only within rows.

`constant` uses the support labels. `tree` is the fixed tree reference.
`released` is the released single-view TabICLv2 run. The two columns for
each training condition end in `_a` and `_b`, for seeds 36701 and 36702.
The name `10000` identifies the original four-source control.
Every condition here uses 10,000 updates.

### 3. Check the decision with a separate calculation

The [CSV reader](course_replay.py) depends only on Python and NumPy.
It does not import the training or selection program. Every dataset is a
paired observation. Recompute both seed means, the three task means,
the ranking, the .02 task guard, both widths of uncertainty interval,
and the recommendation under 48 omissions and 10,000 bootstrap samples.
The [exporter](course_errors.py) compares both computations to absolute
tolerance 10⁻¹² and checks the discrete decisions exactly. The report
stores the CSV digest at full precision alongside the other evidence.

```sh
python -I "$DOC/course_replay.py" "$OUT/matched-scores.csv"
python -P "$DOC/course_archive.py" --source "$OUT/matched-scores.json" \
  --errors "$OUT/matched-scores.csv" --seal "$SEAL" --sha256 "$STUDY" \
  --out "$OUT/outcomes"
```

The archive stores ordinary JSON by condition and reconstructs the
original canonical document to the same SHA-256. A publication requires
the complete six-condition cohort. The CSV independently checks the
decision from aggregate errors. It cannot establish the validity of the
private predictions. That is the job of the previous step.

### 4. Separate mixture choice from the remaining performance gap

The [reference comparison](reference-gap.md) adds twelve paired
comparisons against the tree and the released model. It also asks
whether choosing a different recipe on every dataset with hindsight
would close the gap. This check leaves the recommendation unchanged.

```sh
CSV_SHA256=$(python -c 'import json,sys
print(json.load(open(sys.argv[1]))["errors_sha256"])' "$OUT/matched-scores.json")
python "$DOC/course_gap.py" "$OUT/matched-scores.csv" \
  --sha256 "$CSV_SHA256" --out "$OUT/reference-gap.json"
```

### 5. Check the choice on the second synthetic draw

Keep the six original scores fixed. Follow the [repeat plan](context-replication-plan.md)
and [checkout guide](archive-pins.md) for the alternative draw and
the two schedules. Use the same step-zero and 500-step training
checks. Verify the 5,000- and 10,000-update exports on the original
development panel and save the two trajectory receipts in the same
study directory. A missing seed, schedule or prior comparison is a
reason to report the repeat as incomplete.

Run [the follow-up scorer](repeat_results.py) only with the verified
export files and a complete original study. For this repeat the
selection receipt has the following digest.

```sh
DRAW=8e295c2f83f70f7704dbf9501a318652dc0fef4e2c39c5cf843e6c095bdd1991
echo "$DRAW  $OUT/repeat/selection.json" | sha256sum --check
python -BP "$DOC/repeat_results.py" --root "$OUT" --repeat "$OUT/repeat" \
  --tables "$TABLES" --reference "$BASE/reference.json" --study "$STUDY" \
  --digest "$DRAW" --seal "$SEAL" --out "$OUT/repeat/repeat-results.json" \
  --errors "$OUT/repeat/repeat-errors.csv"
sha256sum "$OUT/repeat/repeat-results.json" "$OUT/repeat/repeat-errors.csv"
```

The check replays the original control and the selected mixture
on the private queries and compares them with the published results.
It reports the second draw's two checkpoints separately. To repeat
the arithmetic without any private data, use the two anonymous CSV
files and [the offline reader](course_repeat.py) in the instructor
pack. The main question is whether both seeds beat their matching
controls and the three task means stay within the specified guard.
Review the comparison with the first draw too. The repeat shares
many training sources and all development datasets with the first
experiment. A second positive result still cannot establish a win
on a new population.

## A practical workshop

Build the [student materials](course_lab.py) only from a complete,
verified six-recipe comparison. Use the hash stored with the results.

```sh
CSV=$(python -c 'import json,sys
print(json.load(open(sys.argv[1]))["errors_sha256"])' "$OUT/matched-scores.json")
python "$DOC/course_lab.py" --errors "$OUT/matched-scores.csv" \
  --sha256 "$CSV" --out "$OUT/workshop"
cd "$OUT/workshop"
python -I workshop.py
python -I course_replay.py errors.csv --sha256 "$CSV"
```

Keep all four files together. Open `workshop.ipynb` in a Python
notebook environment with NumPy, or use `workshop.py` from the
command line. Both use the [same exercises](course/workshop.py.in).
The notebook starts with no answers displayed. In class, ask for a
prediction before running each section. The separate `course_replay.py`
calculation checks the choice without importing any notebook code.

Allow about 75 minutes. Use the same error matrix in each exercise.

1. **10 minutes.** Ask learners to calculate the Brier score of a
   binary prediction with probability .8 on the correct class. The
   answer is .08. With constant error .5 the symmetric skill is
   .42/.58, approximately .72414. Show why it differs from an 84%
   reduction in error.
2. **15 minutes.** Pick one dataset. Calculate the two skills separately
   and then average them. Calculate the skill of the mean error and
   compare the two. The transformation is nonlinear. There are no
   per-query predictions in the file to build an ensemble.
3. **15 minutes.** Compare an ordinary mean over rows with the specified
   task-balanced mean. A multiclass dataset receives weight 1/21,
   while a binary dataset receives 1/87. Ask which target population
   would justify each choice.
4. **20 minutes.** Resample datasets within their own tasks. Keep the
   matching errors, baseline and seeds together. Calculate a difference
   between two recipes for each sample. Compare the central 95%
   interval with quantiles .025/15 and 1 − .025/15. Does the latter
   exclude zero? Did both seeds agree?
5. **15 minutes.** Apply the loss guard to each task average and compare
   the raw leader with the carry-forward choice. Ask what could happen
   on a fresh synthetic population, at a larger model size or with much
   longer contexts. Two seeds and a repeatedly used development panel
   cannot settle those questions.

Keep the endpoint and comparison set fixed when demonstrating alternative
weighting. Treat a new rule or recipe motivated by the results as a new
experiment.
