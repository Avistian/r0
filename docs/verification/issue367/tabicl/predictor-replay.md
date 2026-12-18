# Does the delivered predictor produce the scored predictions?

We replayed the seed 36701 archive for **the search challenger** on all 48 development
tables. Each table started a new interpreter. It received only feature
metadata, labeled context rows, query rows without labels, the class
vocabulary and the extracted program and weights.

The local command reproduced **40,837 query outputs** in order.
Classification checks compared every returned probability, class
name and predicted class. Regression checks compared every point
prediction and both ends of the central 90% interval. The command
also had to return the same grid of 999 quantiles in the prescribed
order. We retained only the 5th and 95th percentiles for the original
regression scores, so only those two quantiles enter the equality check.

| Task | Datasets | Queries |
|---|---:|---:|
| Binary | 29 | 26,080 |
| Multiclass | 7 | 5,060 |
| Regression | 12 | 9,697 |
| Total | 48 | 40,837 |

The [receipt](predictor-replay.json) binds the export to the original
model fingerprint, development report, training schedule and ZIP digest.
We chose the lower-numbered seed independently of the scores. The
mixture ranking uses the average of both seeds' scores. The ZIP runs
one of them. Reproducing saved predictions checks the export on this
machine. The examples, evaluation and model are unchanged. This check
adds zero independent datasets to the performance comparison.

## Repeat the audit

Use the research environment on Linux. Keep the synthetic training
artifacts and private local development folder available to the scoring
process. Downloading data and external inference are unnecessary.
The [verification program](predictor_replay.py) checks the source
of every Python module in the archive against the checkout and runs
the extracted command offline. Test three inputs first by adding
`--sample` with a separate output file.

```sh
python -B "$DOC/predictor_replay.py" --root "$OUT" --tables "$TABLES" \
  --name search --sha256 f2a3feb1a7ee5327a84fa3f8933ad144d67bc3c1d6be113f30bb0139ebce333e \
  --out "$OUT/new-export-check.json"
cmp "$OUT/new-export-check.json" "$DOC/predictor-replay.json"
```

To try the model without development data, use the [three synthetic
examples](offline.md). The instructor archive includes a separate
[exercise](batch-exercise.md) using the first four training tables.

## What to export after repeating training

For the [second draw](context-replication-plan.md), keep seed 36701
again, irrespective of how either seed scores. Use the registered
condition with the extra `-repeat` suffix on the population name.
This keeps the two sets of weights, development predictions and file
digests separate. Always compare both seed scores in the experiment.
Use one checkpoint at a time for inference. The teaching exercise
traces inputs from the first draw.
