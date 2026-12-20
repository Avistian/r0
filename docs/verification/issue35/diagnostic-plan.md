# Why do two regression models predict nearly constant means?

This diagnostic was added **after** observing the first seed of A and B at
7,500 steps. It cannot change the frozen screen, select a checkpoint, choose
a mixture or qualify a winner. It uses no new data or paid compute.

Use the fourth window of the existing frozen tables. The small runs finish
at the end of window three. Require the same unused indices across both
schedules and refuse any overlap. Each table shares its underlying function
with earlier passes. These are new rows from familiar tables.

Select 24 regression, 12 binary and 12 multiclass tables by the first
indices per task in a NumPy permutation of the unused cache positions
(seed 35851). Use the same positions and the same per-table context
permutation across the eight final small checkpoints. Keep the features,
queries, label histogram and query truth fixed. Compare the observed
labels to a random permutation of the 768 context labels. Use CPU FP32.
The diagnostic operates on the same rank inputs as training.

Measure the median relative RMS variation across query states at the
input to ICL and after the final normalization. Measure variation of
predicted means in query standard deviations, or mean total variation
from the table-average probability vector. For regression check raw
quantile-channel variation too. Average Brier or context-standardized RMSE
across tables within task type. Report changes on shuffling. A constant
distribution can lower pinball loss while ignoring the query features.

As a positive control use the archived #367 seed 36701, paper-width
10,000-update Muon model on the identical examples. That model trained
on all four windows. Its job is to check the code path and label
intervention. Its scores cannot establish superiority over the small
models or attribute differences to width, optimizer or training duration.
