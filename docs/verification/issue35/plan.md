# Architecture screen on the frozen #367 draw

Frozen before the first A100 test, 20 December 2026. This is one conditional
architecture comparison for [#35](https://github.com/Avistian/r0/issues/35).
It cannot settle prior interactions, held-out accuracy, large-scale performance
or issue closure. Do not select on #407. The budget covers this screen only.

## One change per contender

Use the [paper review](../../research/0035-tabular-architecture-evidence.md)
to motivate three hypotheses. These are clean-room adaptations. All four arms
use the same input ranks, cyclic triples, context label injections, column
inducing blocks, rotary feature coordinates, four CLS, query scaling and
specialist heads. A seed initializes each specialist independently from the same
random stream. Draw any extra parameters after all shared weights.

| Arm | Operation | Risk to check |
|---|---|---|
| A · `tabicl` | All column blocks, then all row blocks, then dense ICL. | Reference cost grows quadratically with context. |
| B · `axial` | Interleave one induced column block and one row block until both stacks finish. CLS travels along the row path only. | Extra grid transposes may erase the benefit of earlier interactions. |
| C1 · `latent-row` | Sixteen evolving receivers, including four CLS, read the receivers and fixed feature states in each row block. | Compression may discard interactions. Check wide tables. |
| C2 · `induced-icl` | In block one, 512 learned slots and all queries read the entire context. Only the slots supply keys and values in deeper blocks. | Rare events may be lost. Check minority recall and calibration. |

The pilot width is `small` from the r0 v2 implementation, 48 channels, four
heads, 32 inducing tokens, two column blocks, two row blocks, four ICL blocks.
The 512 ICL states in C2 are separate from the column states. The CPU fixture
uses eight. B keeps compute and depth matched instead of introducing a
12-layer full dual-axis model. These choices keep the experiment interpretable.
If the small screen completes and remaining reservations suffice for all four
arms at `paper` width (128 channels, eight heads, 128 inducing tokens and
3/3/12 blocks), repeat the same design and report it separately. Require at
least 5,000 updates per arm and seed at the second width. Do not substitute
one width's measurements for another.

## Immutable inputs and training

Use the [corrected second draw](../issue367/tabicl/context-replay.md)
`g35-native-b1-h0-m6` (`search-repeat`) and
[the original schedules](../issue367/tabicl/paired-stream.md) for seeds
36701 and 36702. Check archive and index against
[the pins](../../../scripts/mixture367/search-repeat-pins.json). Check both
full schedule digests, including monitors, and the derived FP32 cache against
[frozen.py](../../../scripts/architecture35/frozen.py). Each pass sees the same
10,000 distinct tasks shuffled in the original order, one disjoint view per
task per pass. Use the same class orders, 768 labeled rows and 256 queries.
Each update contains exactly four views with the original varying widths.
One view per forward pass, no repacking between updates. Average losses by
the number of views per specialist. Clip each active specialist at norm 10.
Absent specialists skip that update. No fine-tuning, ensembling, augmented
test views or early checkpoint selection.

Use a fresh control. All four arms switch together from #367's Muon to
fused AdamW (weight decay 0.01, peak LR 0.0008, 1% ramp, cosine to 10%).
Train ten logits with cross entropy and 999 outputs with mean pinball.
Use BF16 autocast with FP32 master parameters, normalization, query scaling
MLPs and loss. Require finite losses and gradients. Dynamically compile the
nonfinal row blocks and restrict SDPA to Flash. Check actual recorded
operators in both directions. Gate continuation on the exact step and recipe
including seed, horizon, input digests, model and optimizer.

## Budget and hardware

The [ledger](../../../scripts/architecture35/budget.py) fixes the prior
reservations at $324.97814160. The extra maximum is $50, gross ceiling $375,
each submission below $2 including an overhead allowance. Count failures.
Use the [published rates](https://modal.com/pricing) and record actual
billing separately if available. A survey qualifies speed on a disposable
copy of each arm. Measure 64 frozen batches after warmup. Before any quality
scores, choose the largest common horizon in 2,500 / 5,000 / 7,500 / 10,000
updates that fits all eight cells at the slowest seconds per update,
allowing 1,300 productive seconds per reservation and holding one slot in
reserve. See [the executable rule](../../../scripts/architecture35/screen.py).
Resume interrupted cells first and preserve any incomplete result.

Independently measure one table per step at 4,096 and 10,240 rows by 512
features, 75% context, three timed updates and three inference calls after
warmup per specialist. Use synthetic tensors for these allocation tests only.
The frozen views do not contain 10,240 rows. Report peak allocated GiB,
latency, profiler evidence and MFU (3 × executed forward matmul FLOPs per
second divided by 312 TFLOP/s, excluding recomputation). Flag below-control
MFU, below 30%, and misses of the 50% target. Record resident frozen-stream
throughput separately. Neither test establishes live generator throughput.

## Quality and decision

Evaluate untrained weights, halfway and final checkpoints on the same local
48 development splits (29 binary, seven multiclass, 12 regression). Pin
the [panel](../issue366/search/robust/tabarena.csv) to SHA-256
`47cf502c2ba141e790eb60e886c135d364d7a2492c2acb6b1c21e5f31f026bb0`.
Use the original per-dataset source and split identities and keep raw
predictions private. Evaluate only final-step results for selection. Report
classification Brier score and regression RMSE against the context-only class
frequencies or target mean. Skill is (constant error − model error) divided
by their sum, or zero when both vanish. Average datasets within task type,
then task types equally, then the two seeds. Pair by dataset and seed.
Bootstrap datasets within task type 10,000 times (seed 36709) keeping both
seeds together. Report 95% intervals and a familywise Bonferroni interval for
the three contrasts with A. These do not capture training-seed uncertainty.

A candidate must gain at least 0.01 mean Skill over A, lose no more than
0.02 in any task type and fit training and inference at 10,240 × 512 in
64 GiB allocated. Report seed reversals and uncertainty even when a point
estimate qualifies. Keep contenders within 0.01 of the best for later
confirmation, including A. No forced winner. Report calibration, interval
coverage, slices and measured training cost independently of the ranking.

