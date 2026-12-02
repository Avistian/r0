# Issue 29 tree extreme-case cards (T29-08)

Each card is an authored `RecursiveForest` record with probe rows and answers
derived by hand from the rules below, not copied from generator output. Feature
indices are zero-based, so "x0" is the issue's "x1". Paths list visited node
indices from the root to the leaf, one path per tree. Routing is float64 and
inclusive: a row goes left when `x[feature] <= threshold`, otherwise right.
Declared node intervals record the region a node owns; they do not clip inputs.
Regression forests divide each reached leaf value by the tree count, rounding
each quotient to float64, then add the quotients exactly (`math.fsum`), so the
result is the correctly rounded sum of the rounded quotients. Classification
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
| three-way-vote-tie | Three classes. Tree A: `x0 <= 0.25` gives 0, else 1. Tree B: `x0 <= 0.5` gives 1, else 2. Tree C: `x0 <= 0.75` gives 2, else 0. Votes for 0.1, 0.25, 0.4, 0.6, 0.9 are (0,1,2), (0,1,2), (1,1,2), (1,2,2), (1,2,0). Three-way ties at 0.1, 0.25 and 0.9 give 0, 0, 0 under `smallest`, 2, 2, 2 under `largest` and tree A's vote 0, 0, 1 under `first-tree`. 0.4 and 0.6 are 2-to-1 majorities, 1 and 2. |
| extreme-finite-leaves | Two stumps, `x0 <= 0` and `x0 <= 1`, each with leaves +M (left) and -M (right), where M = 1.7976931348623157e308 is the largest float64. At -1 both trees give M: M/2 + M/2 = M, with no overflow, although M + M would overflow. At 0.5 the votes are -M and M, so the mean is exactly 0. At 2 both give -M. A generated task keeps targets of ±M and 0. |
| subnormal-leaves | Two identical stumps `x0 <= 0` with leaves 5e-324 (the smallest subnormal) and 1e-323 (twice it). At -1, 5e-324/2 rounds to 0 in float64 (ties to even), so the forest returns 0.0, not 5e-324. At 1, 1e-323/2 = 5e-324 exactly and the sum is 1e-323. This records a precision limit of the current divide-then-sum mean, not a desired property. |
| cancelling-ensemble | Four trees in order: A = `x0 <= 0` ? 1e16 : 1, C = constant 1, B = `x0 <= 0` ? -1e16 : -1, D = constant 0. At -1 and at the tie 0 the leaves are 1e16, 1, -1e16, 0: the quotients 2.5e15, 0.25, -2.5e15 and 0 add exactly to 0.25. Adding them left to right in float64 would give 0, because 2.5e15 + 0.25 rounds back to 2.5e15. At 1 the leaves are 1, 1, -1, 0, which also give 0.25. |
| identical-trees-three | Three copies of the stump `x0 <= 0.5` with leaves 0.9 and 2. A forest of identical trees has paths identical to one tree's, but its mean need not equal the leaf: fl(0.9/3) = 5404319552844595/2^54 ≈ 0.29999999999999998890, and three of those add exactly to 16212958658533785/2^54 ≈ 0.89999999999999991118. That sum lies exactly halfway between the float64 values 0.8999999999999999 and 0.9; ties-to-even rounding picks 0.8999999999999999. 2/3 rounds to 0.66666666666666662966, and three of those round back to exactly 2. |
| identical-trees-four | Four copies of the same stump. Division by a power of two is exact for normal numbers, so the forest returns exactly 0.9 and 2, the single tree's values. |
| deep-sparse-tree | Three features; every split uses only x2, so x0 and x1 are nuisance features. Split k (k = 0..9, node 2k) is `x2 <= 2^-(k+1)`; its right leaf (node 2k+1) has value k+1 and its left child is the next split. After split 9 the left leaf is node 20, at depth 10 (the record's maximum), with value 100. 0.75 > 1/2 gives path (0, 1) and value 1. 0.5 ties 1/2, goes left, then 0.5 > 1/4 gives (0, 2, 3) and value 2, as does 0.3. 0.001 is at most 2^-9 = 0.001953125 but greater than 2^-10 = 0.0009765625, so it walks all ten splits and ends at node 19 with value 10. 2^-10 itself ties the last split and reaches node 20 (value 100), as do 0 (with nuisance values ±1e9) and -3, which lies outside the declared interval. |
| rare-branch | Root `x0 <= 0`: left leaf -1. Right child `x0 <= 5e-324` over (0, 1]: its left leaf (node 3, value 7) needs 0 < x0 <= 5e-324, which only the single float64 value 5e-324 satisfies; its right leaf has value 1. -0.5, 0 and -0.0 (which compares equal to 0) give -1; 5e-324 gives 7; 1e-323 and 1 give 1. The generated task never reaches node 3, though the leaf is reachable. |
| imbalanced-classes | Three classes. Root `x0 <= 1` gives class 0. Its right child `x0 <= 5` gives class 1, else class 2. 0 and the tie 1 give 0; 1.0000000000000002 (the next float64 above 1) and the tie 5 give 1; 6 gives 2. In the generated standard-normal task, class 0 has 12 rows, class 1 has 4 and class 2 has none. Generation accepts this absent class without retrying, and the task's class vocabulary still lists all three classes. `task_class_counts` records the exact counts. |

`empty_leaves` lists leaves no finite row can reach; generated tasks must never
reach them. `task_occupied_leaves` lists, per tree, exactly which leaves the
generated standard-normal task rows reach.

The test also recomputes every regression answer with exact rational arithmetic
on the rounded quotients.

These cards cover the T29-08 boundary, tie, constant-stump, one-occupied-leaf,
empty-leaf, repeated-split, extreme finite leaf, subnormal, cancelling-ensemble,
perfectly correlated (identical-tree), multi-way vote-tie, deep sparse tree,
vanishingly rare branch and imbalanced or absent-class cases.

## Fitted-ensemble aggregation cards

`fitted/` holds authored `FrozenFittedTreeFunction` split tables, the frozen form
of fitted sklearn forests and gradient boosting. Leaves have feature -2. Routing
casts each input to float32 and goes left when it is `<=` the float64 threshold.
`probability_mean` sums the reached class-probability leaves and divides by the
tree count. `majority` turns each tree into a one-hot vote for its most probable
class (the lower index on ties) and averages the votes. Boosting adds
`learning_rate × leaf` to the initial score. With K classes, tree i feeds
class column i mod K. The label is the class whose score is largest; ties go to
the earlier class in the record's ordered class list.

```sh
uv run pytest tests/priors/test_fitted_ensemble_cards.py
uv run python scripts/fitted_ensemble_walkthrough.py --out /tmp/r0-fitted-ensembles
```

The test walks every tree in plain Python and recomputes each average, vote and
margin with exact rationals. It does not use the evaluator as the only oracle.
It also decomposes each boosted prediction through one-tree outputs, and
replays a generated task from a saved archive.

| Card | Hand derivation |
| --- | --- |
| probability-vs-vote | Two classes, four trees. Tree A: `x0 <= 0.5` gives (0.875, 0.125), else (0.125, 0.875). Trees B, C, D: `x0 <= 0.25` gives (0.4375, 0.5625), else (0.5625, 0.4375). At 0 and the tie 0.25, A strongly prefers class 0 and B–D weakly prefer class 1. The probability mean is (0.875 + 3 × 0.4375) / 4 = 0.546875 for class 0, so the label is 0. The hard vote is one to three, (0.25, 0.75), so the label is 1. At 1 the roles swap: the mean gives class 1 (0.546875) and the vote gives class 0 (0.75). At 0.4 and the tie 0.5 every tree prefers class 0, so both rules agree: the mean is (0.640625, 0.359375) and the vote is (1, 0). The standalone `pool_leaf_probabilities` reproduces both rules exactly. Its weighted geometric pool gives class 0 the probabilities 7/(7+3√3), 3√3/(3√3+√7) and 3√3/(3√3+7) in the three regions. Its labels follow the arithmetic mean here, but its probabilities differ. |
| boosting-sigmoid | Two classes, initial log-odds -0.75, learning rate 0.5, four stages. S0: `x0 <= 0` gives -1, else 1. S1: `x0 <= 1` gives 0.5, else 1.5. S2: `x1 <= 0` gives 0.25, else -0.25. S3: constant 0.25. At (-1, -1) the stage contributions are -0.5, 0.25, 0.125 and 0.125, which add to 0, so the margin is -0.75. At (0.5, -1) they are 0.5, 0.25, 0.125 and 0.125, so the margin is 0.25. At (0.5, 1), S2 gives -0.125 and the margin is exactly 0: the probability is exactly 0.5 and the tie goes to class 0. At (2, 0), x1 ties S2's threshold and goes left, and the margin is 0.75. The class-1 probability is 1/(1+e^-margin), so the labels are 0, 1, 0, 1. Averaging the same four trees with the `mean` combiner gives 0, 0.5, 0.375 and 0.75. That drops the initial score and the learning rate, so it is not the boosted prediction. |
| boosting-softmax | Classes 2, 5 and 9 in that order, so score columns 0, 1 and 2 correspond to labels 2, 5 and 9. The initial scores are (0, 0.5, -0.5) and the learning rate is 0.5. There are two stages of three trees, and tree i feeds column i mod 3. Stage 1: `x0 <= 0` gives 1, else -1 (column 0), constant 0 (column 1), and `x0 <= 0` gives -1, else 1 (column 2). Stage 2: constant 0.5 (column 0), `x0 <= 0` gives 0, else 2 (column 1), and `x0 <= 0` gives 0.5, else -1 (column 2). For -1 and the tie 0 the margins are (0.75, 0.5, -0.75), so the label is 2. For 1 they are (-0.25, 1.5, -0.5), so the label is 5. Probabilities are the softmax of the margins. |

Fitted-backend export parity and diversity/resource reporting are separate
follow-up work. Passing these checks says nothing about downstream learner
benefit.
