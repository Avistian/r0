# Issue 29 tree extreme-case cards (T29-08, boundary and structure)

Each card is an authored `RecursiveForest` record with probe rows and answers
derived by hand from the rules below, not copied from generator output. Feature
indices are zero-based, so "x0" is the issue's "x1". Paths list visited node
indices from the root to the leaf, one path per tree. Routing is float64 and
inclusive: a row goes left when `x[feature] <= threshold`, otherwise right.
Declared node intervals record the region a node owns; they do not clip inputs.
Regression forests return the mean of the reached leaf values. Classification
forests return the majority label, with the forest's declared tie policy.

Check every card through the public API, a generated task and a saved archive:

```sh
uv run pytest tests/priors/test_tree_extremes.py
uv run python scripts/tree_extremes_walkthrough.py --out /tmp/r0-tree-extremes
```

The walkthrough writes, per card, the observed paths and outputs beside these
answers, the generated task rows with their paths and leaf counts, and a saved
archive that it reloads and regenerates.

| Card | Hand derivation |
| --- | --- |
| boundary-stump | Root `x0 <= 0.25`: left leaf -2, right leaf 3. 0.24 and 0.25 go left (0.25 ties the threshold and the rule is inclusive); 0.26 goes right. The neighbouring float64 values 0.24999999999999997 and 0.25000000000000006 go left and right. Changing only the nuisance feature x1 (-7, 0, 1000) never changes the path. -5 and 5 lie outside the declared interval [0, 1] and still route left and right. |
| constant-stump | The root is a leaf with value 1.5. Every row, including ±1e300, has path (0) and output 1.5. |
| empty-leaf-depth-two | Root `x0 <= 0.25`. Left child `x1 <= 0.5`: leaves -2 and -1. Right child repeats `x0 <= 0.25` over the interval (0.25, 1]. Its left leaf (node 5, value 99) needs x0 <= 0.25 and x0 > 0.25 at once, so no finite row can reach it: it stays empty and 99 never appears. (0.1, 0.5) ties x1 and goes to -2; (0.25, 0.9) ties x0 and goes left, then to -1; 0.25000000000000006 goes right twice, to 3. |
| one-occupied-leaf | Root `x0 <= 1e6`: left leaf 4, right leaf -4. Standard-normal task rows and the probes -3, 0, 3 and 1e6 all go left, so a generated task occupies one leaf. The next float64 above 1e6, 1000000.0000000001, reaches the right leaf, so that leaf is rare, not structurally empty. |
| class-tie | Tree A: `x0 <= 0.25` gives label 0, else 1. Tree B: `x0 <= 0.5` gives label 1, else 0. Votes (A, B) for 0.1, 0.25, 0.3, 0.5, 0.6 are (0,1), (0,1), (1,1), (1,1), (1,0). The tied rows 0.1, 0.25 and 0.6 resolve to the smaller label under `smallest`, the larger under `largest`, and tree A's vote under `first-tree`: 0, 0, 0 / 1, 1, 1 / 0, 0, 1. Rows 0.3 and 0.5 are unanimous 1. |

`empty_leaves` lists leaves no finite row can reach; generated tasks must never
reach them. `task_occupied_leaves` lists, per tree, exactly which leaves the
generated standard-normal task rows reach.

These cards cover the T29-08 boundary, tie, constant-stump, one-occupied-leaf,
empty-leaf and repeated-split cases. Rare branches, class imbalance, extreme
finite leaf scores, deep sparse trees, cancelling ensembles and fitted-backend
export parity are separate follow-up work. Passing these checks says nothing
about downstream learner benefit.
