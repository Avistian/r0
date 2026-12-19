# Do both classifiers find rare cases at the same false alarm target?

Use the corrected draw's two 10,000-update classifiers and the same frozen
official TabICLv2 classifier. This is a new development diagnostic prompted
by the low minority recall and the differences in average precision. It
does not change the mixture decision or the paired training experiment.

1. Use the same 16 development datasets with minority share strictly below
   20% among labeled examples. Keep all original questions in order.
   Define the minority class on the full labeled context only.
2. Within each class with n labels, randomly withhold floor(n / 4) examples.
   Use one NumPy default generator seeded by [36793, dataset position]
   with one-based positions in the original panel and the original class
   order. Keep the remaining labels and both subsets in original order.
   Each predictor sees exactly the same remaining examples.
3. Score the withheld rows as queries first. Do this before passing any
   test questions to the prediction routine. Retain the minority probability
   on each of the m majority calibration examples. Set r = floor((m+1)/100)
   and the cutoff to the r-th highest such probability. Flag a row if its
   minority probability strictly exceeds the cutoff. Keep ties below.
   This targets about 1% false positives. Finite ranks, ties and distribution
   shift can all change the achieved rate. If r is zero, flag nothing.
4. Predict each original question once from the same reduced label set.
   Record the default decision and the new decision using exactly these
   probabilities. No gradients, model weight changes, query-label choices
   or mixing of predictions are allowed. Keep per-question files local.
5. Compute recall and false-positive rate separately on each dataset.
   Average over datasets and training seeds. Compare released minus corrected,
   pairing by dataset and keeping both seeds together across 10,000 resamples
   with seed 36709. Report the 95% intervals descriptively. A common target
   does not establish a common achieved false-positive rate.

The [results and reproduction steps](context-cutoffs.md) retain this
distinction.
