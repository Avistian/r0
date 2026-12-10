# Follow one query through the tiny learner

This lesson inspects fixed random parameters. It demonstrates conditional
computation, not learned prediction quality. The [accepted contract](../specs/0031-learner.md)
explains every adaptation from TabICLv2. Open `notebooks/learner.ipynb` for the same
public implementation in Jupyter or Colab.

```mermaid
flowchart TD
  V[PredictorView: 8 context rows, 4 queries, 4 features] --> P[Context-only typed preprocessing]
  P --> E[Grouped cell embeddings: 12 x 4 x 16]
  Y[8 context labels only] --> E
  E --> S[Column summaries: 4 groups x 4 states x 16; context keys only]
  S --> B[Each cell reads summaries: 12 x 4 x 16]
  E --> B
  B --> R[Within-row attention: 12 x 8 x 16; 4 CLS plus 4 cells]
  R --> C[Concatenate 4 CLS: 12 x 64]
  Y --> C
  C --> I[Row ICL: 12 receivers read 8 context keys]
  I --> Q[Query representations: 4 x 64]
  Q --> H[Typed head: 4 x 32 logits or 4 x 19 raw quantiles]
  H --> D[Declared-class probabilities or original-unit quantiles and median]
```

A column summary lets a cell adapt to the labeled context distribution. Within-row
attention combines that cell with the other features of its row. The four CLS
states compress the table width into a fixed row vector. Finally each query reads
the context row vectors and produces task-specific outputs. Context labels enter
early and late; query labels have no public argument or hidden placeholder path.

Run the walkthrough from a configured checkout:

```sh
python3 scripts/run_check.py python scripts/learner_walkthrough/run.py --out /tmp/learner-forward
python3 scripts/run_check.py python scripts/learner_walkthrough/coverage.py --out /tmp/learner-coverage
```

Use a new output directory each time. For deliberate environment reuse set
`UV_PROJECT_ENVIRONMENT` as documented in the README. Each task folder includes
`forward.html`, actual predictor rows, raw and decoded predictions, fitted statistics,
attention tensors, fixed weights, hashes, a hand calculation and comparison deltas.
The separately named `privileged-task.zip` retains the full generator record; it is
never a forward input. The generator produces 16 rows; the teaching view retains
8 context rows and the first 4 query IDs from that recorded split. Other query rows
remain in the archived task. The source selection is explicit rather than filtered
by output quality.

## Hand-check one attention output

For one scalar head, q=0, keys=(0,1), values=(2,4): both scores are zero, softmax
weights are (0.5,0.5), and the readout is 3. This illustrates attention mechanics.
It is not the final prediction of the reference learner.

`hand-calculation.json` repeats the calculation for **actual captured vectors**:
dot(q,k)/sqrt(head width), stable scalar softmax, and a weighted sum of value
coordinate zero. Compare its independent Python result with the saved attention
readout. The test suite also independently reconstructs a selected final affine
head output from the saved hidden vector, weight row and bias.

For classification, inspect `head.raw` and `valid_classes`, then normalize only
valid declared logits. A class absent from context retains a valid output slot.
For regression inspect 19 raw standardized values, inverse location/scale, sorted
quantiles and the tenth value (median). Sorting repairs order; it does not establish
coverage calibration. Feature masks, missing-cell states and the visibility matrix
are in the tensor archive and HTML details.

## Controlled comparisons and exercises

Predict before running each change, then compare the retained outputs:

1. Reverse context rows **and** labels. Outputs should stay equal within tolerance.
2. Reverse labels without rows. Outputs are allowed to change; the paired data changed.
3. Duplicate a query with a new row ID. Both copies should match.
4. Split query rows into separate calls. Each result should match its original row.
5. Change only inaccessible query labels on an Episode, then obtain its PredictorView.
   Inputs and outputs should remain identical. Passing the full Episode must fail.
6. Compare an observed zero, `None`, and an excluded padded feature. Zero is observed;
   `None` contributes a learned missing state; excluded padding is removed entirely.
7. Declare A/B/C but provide only A labels in context. All three probabilities remain
   available. Dropping B/C would change the prediction problem.
8. Transform regression context targets by `3*y+100`. Standardized targets stay the
   same, so decoded predictions must transform by the same affine rule, within tolerance.

A bad normalizer fitted on context+queries changes the representation of query A
when extreme query B is appended. A bad attention mask that admits query B as a
key/value also lets B change A. The isolation fixtures use precisely these
counterexamples; an otherwise plausible probability vector would not detect them.

## Coverage and limits

The matrix includes saved existing analytic/smooth/SCM/composition generators,
hard and soft trees with constant and model leaves, oracle input fixtures, numerical
extremes, missingness, rare/absent classes, and a wide/long correlated table.
Each case records its origin and exact recipe where available. Tests additionally
exercise mixed typed inputs, rare versus unknown categories and nanosecond timestamps.
A numerical rejection is retained as a rejection, not retried until it passes.

A single case per regime is a witness, not exhaustive coverage of combinations.
Untrained outputs cannot establish learning, superiority or calibration. The Colab
candidate configuration is available for #32; this notebook has no training loop
or optimizer checkpoint recovery yet. Local CPU execution and hosted GPU execution
must be reported separately.

Inspect the [saved examples](0031-examples/README.md) directly without generating
data, and the [41-case coverage record](0031-coverage.json) for exact dispositions.

The [regime witness table](0031-regime-witnesses.csv) shows an actual context row,
context label, first query and fixed-parameter output for each executed case.
These are excerpts, not a reconstruction of the entire episode; use the script
for complete rows, weights and intermediate tensors. Every successful case also
checks that the first query agrees when predicted alone.

| Regime | What the learner sees / how the task arises | Failure to inspect | Exercise and answer |
| --- | --- | --- | --- |
| Linear, grouped, quadratic, polynomial | Numeric rows from the existing frozen function; feature/label pairs enter the same three stages | Treating nuisance or redundant columns as metadata | Remove a feature: output may change; row permutation still must not |
| Fourier, periodic, radial, sinusoidal, GP | Smooth function observations; frequencies/kernel truth stay in the archive | Feeding latent function values into prediction | Change only privileged mechanism description: output cannot change |
| SCM and composition | Observed node channels and composed-function rows; hidden graph is not a feature | Leaking graph or source identity | Swap source-task identity while retaining PredictorView: identical output |
| Hard, soft, model-leaf, oblique trees | Numeric observations generated by routing or soft leaf mixtures | Mistaking forward compatibility for learned boundary recovery | Move a query across a boundary: output may change; no accuracy guarantee |
| Oblivious and fitted snapshots | Frozen bit-route or fitted split-table outputs become context labels | Claiming a new fit from a retained snapshot | Reorder context with labels: invariant despite the tree origin |
| Missing, typed, ordinal, timestamps | Explicit states and schema plus context-only transforms | Zero/missing/padding conflation; timestamp precision loss | Inspect adjacent nanosecond values: centered differences remain distinct |
| Rare/unknown categories | Context vocabulary retains frequent categories and separate rare/unknown codes | Fitting the vocabulary on query categories | Add a new query category: previous query outputs must stay equal |
| Weak/constant/noisy/coarsened observations | Small, repeated or corrupted observable values; no hidden clean-target path | Silently dropping weak tasks or predicting privileged clean values | Constant context targets: untrained predictions need not be constant |
| Heavy/extreme values | Large finite observations, recorded feature saturation, checked inverse target units | Hidden cross-query fallback or infinite decoded outputs | Append an extreme unrelated query: existing predictions stay equal or the unsupported call fails explicitly |
| Imbalanced, absent, maximum classes | Declared slots preserved independently of observed frequency | Dropping absent classes or silently truncating the schema | One observed class with three declared: retain three normalized probabilities |
| Wide/long correlated table | All admitted rows/columns inside the named caps | Padding-dependent grouping or cross-episode statistics | Mask padding then compare: retained predictions must agree |
