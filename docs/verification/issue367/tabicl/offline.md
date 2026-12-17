# Try one r0 transformer on a table

The local archive contains two independently trained models. A classification
table uses `classification.npz`, a regression table uses `regression.npz`.
One input produces one forward pass through the selected model. Both models
started with fresh weights and trained on synthetic tables. These are
development checkpoints. The archive excludes optimizer state, upstream
weights and real data.

## Run the three examples

Extract the ZIP into a new directory. Use Python 3.12 with NumPy 2.5.5
and PyTorch 2.15.0. No GPU or network access is needed. From the directory
containing `predict.py`, run the commands below.

```sh
sha256sum --check SHA256SUMS
python predict.py --weights . --input binary.json
python predict.py --weights . --input multiclass.json
python predict.py --weights . --input regression.json
```

Compare the outputs with the three `*-expected.json` files. Those numbers
are predictions captured from the full training checkpoint. They are useful
for checking the export. Small rounding differences are possible across
CPUs. The toy tables use an invented continuous value and a plant category.
The binary example asks which side of zero the value is on. The multiclass
example maps plant names to three labels. The regression example follows
`1 + 2 × value`. These checks do not estimate prediction quality.

## Try a new table

Copy a matching JSON example and keep the following fields.

- Give each row a unique string `id` and a `values` list in feature order.
  Use numbers for continuous features, strings for categories and `null`
  for missing values.
- Provide the labels of the observed rows in `context_targets` in the same
  order as `context`. Put the rows to predict in `queries` without labels.
- Use `binary` for two classes or `multiclass` for three to ten. List
  the string labels in `classes` in the desired probability order. Use
  `regression` for real targets with an empty `classes` list and
  `class_provenance` set to `null`.

The output includes query IDs in order, predictions and, for classification,
the class list and probability vector per query. Append `--quantiles` for
the 999 regression levels and predictions per query. The intervals are
uncalibrated. `predictor.json` identifies the condition, model fingerprint,
training recipe and schedule digest.
