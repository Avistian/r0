# Instructor lab · Can the generator keep up?

**Duration** 55 minutes. Use the eight Systems lab sections in the offline
course reader. The learner needs a calculator and the CSVs in the
[measurement directory](../../../graph-supply/). No cloud account is needed.

**Outcome** Each team should be able to defend a decision to scale, change
the implementation or stop. Ask for units, denominators, and one observation
that would change their decision. Keep model quality separate from execution
speed. The mixture experiment and the engineering measurements answer
different questions.

## Minutes 0–8 · Follow a request

Start with 200 requested Stage A tables. Assign 70 typed, 39 native,
39 History, 39 Nine-wide and 13 Equal-weight slots. These are engineering
quotas after rounding. The selected stock contained 9,351 graph-based and
649 Equal-weight tables per 10,000. The 93.5% and 6.5% targets move one
table in 10,000. In Stages B and C only the graph sources remain.

Have a student play a slow worker. Refuse the first rare binary candidate.
The worker must retain its source, class count and requested minority stratum
when drawing again. If teams take the next arbitrary success, ask them
to predict which sources will disappear first. Check admitted tables as well
as attempted proposals. A source may generate a valid table that the signal
filter then rejects.

The corrected schedule distinguishes ordinary and rare binary tasks.
At 4,096 rows the first 3,072 labels form the fitting prefix. The rare
cell requires 32 to 612 less-frequent labels in that prefix. Of the 2,950
typed binary requests per 10,000 Stage A tables, 1,680 request that cell.
Track known categorical columns through encoding. A number in storage
does not determine its semantics. Observe missingness, aliases, constants
and target predictability on the appropriate rows. The long-stage
correction also enforces binary strata. Its CPU study must stay separate
from the earlier GPU records.

**Worked count.** In [the two linked windows](../../../graph-supply/linked-summary.csv),
8,953 graph fits contributed 11,220 tables. Another 780 came from
Equal-weight. The total is 12,000. Reporting 12,000 independent graph
functions would overstate diversity. Group related draws together when
building a holdout. Up to four disjoint draws are permitted per graph.
A continuation keeps the function, draws new rows and must pass screening
again. A rejection and its CPU cost remain in the trace.

## Minutes 8–18 · Make a tall table safely

Draw a parent node, a categorical node and a target. Ask how often each
function is sampled when increasing from 4,096 to 60,000 rows. Fit once,
then evaluate independent noise blocks in topological order. Freeze
parameters and category boundaries. Retain the native one-pass path where
the original 4,096-row sampler requires it. Calibrate the tall extension
on at most 4,096 independent rows.

- Output values and regression targets use float32. Classification targets
  remain integers. Avoid building 60,000 rows of per-tree scratch space.
  Tile the gather, reuse parent-projection buffers and preserve reduction order.
- Reuse repeated distance inputs. For noninteger powers, screen candidates
  in parallel and recompute near ties precisely. Large EM evaluations
  refine the important candidates. These numerical changes justify an
  explicit prior ID and a paired distribution audit.
- Use at most 4,096 labeled support rows for out-of-bag scoring. Routing
  trains on at most 2,048. For a dense ExtraTrees fit, preserve bootstrap
  indices and random cut streams while accumulating row-wise split statistics.
  Record use of the pinned implementation on tied responses. Never change
  an invalid routing score into an admission.
- Optionally schedule independent work after a slow slot exhausts a page
  of 16 attempts. Its next grant comes from a high address range. Under the
  ordered reuse rule its graph cannot supply the subsequent lower-address
  slot. Starting that suffix becomes safe. Record these grants for replay.

**Arithmetic.** 14 full blocks and 2,656 tail rows fill the table. At
512 columns a float32 block occupies 8 MiB. The full result occupies
117.1875 MiB. This lower bound says nothing about total process memory.
Use [the CPU profile](../../../graph-supply/mechanisms.csv) to compare the
kernel and graph views. At 60,000 rows the median full linear graph took
3.240 s and the EM graph took 9.011 s. For each mechanism the monitor
records all four attempts, including refusals. An isolated kernel uses
a controlled shape. Subtracting these medians does not isolate a causal
effect because the graph structures also differ.

**Counterexample.** The rejected fourth-power distance shortcut gave
KS 1.0 at address 1052100396, with 168 failed features. Both versions
still passed ExtraTrees. Ask why pass-rate equality missed the problem.
Require identical missingness, a maximum per-feature KS below 0.02,
regression-target KS below 0.02, and at most one percentage point change
in any class share. Verify each filter decision. In the retained two
v7 checks there were 4,887 comparable pairs and 348 joint refusals.
One comparable pair differed numerically, with maximum KS 1/4,096.
The tall reference is a separate traversal under the same extension
policy. Both traversals can still share a logical error. An invalid
regression score found later motivated the explicit arithmetic checks.

## Minutes 18–30 · Fit the actual learner

The paper-sized case has independent classification and regression
specialists. Only the relevant one trains on a given group. Keep separate
parameters, loss scales, optimizers and validation histories. Do not divide
the bill by two when a smaller model shares parameters. The activation and
attention work may be unchanged.

1. Choose a shape. Read the resident sweep's measured batch and peak.
   Model a batch of 43 at 1,024 × 64, four at 4,096 × 256 and two at
   the larger full widths. Count the tile and recomputation policy as
   part of the choice. Never make a table wider or longer to fill memory.
2. Keep the attention sequence intact. Tile independent axes and checkpoint
   selected blocks. Recompute saved intermediates during the backward pass.
   Compare throughput, peak allocation and numerical errors at matched inputs.
3. Group compatible shapes. A shape bucket controls execution. A fresh
   draw of sizes and tasks controls exposure. Audit the distribution by
   role and class count, and test whether shapes alone predict tasks.
   Never resample a difficult slot because a convenient batch is available.
4. Pack adjacent projection matrices without changing parameter ownership.
   In the last row layer only four summary outputs are consumed. Compute
   four queries against all feature keys and values. Verify the last
   feature still receives a gradient. Speed rose by about 17% in the
   matched 4,096-row diagnostic while useful MFU fell slightly.
5. Compile repeated row blocks on stable shapes. Verify the compiled
   backward, Flash SDPA and fused AdamW with execution records. Use FP32
   master parameters with BF16 operations. More aggressive precision
   requires separate prediction and gradient comparisons. Neither a
   configuration flag nor a high memory number proves dispatch.
6. Accumulate table-weighted gradients. For groups of 8, 8 and 2 tables,
   compute (8g₁ + 8g₂ + 2g₃)/18 before clipping once. The last group
   has 11.1% of the weight. Averaging three group means would give it
   33.3%.

Ask why the original pilot could exceed its 16 GiB host limit with only
2.2 GiB peak GPU allocation. Compilation state, worker processes and
staging live on the host. Measure each separately. Failing early with
a useful log is preferable to silently training on a smaller task.

## Minutes 30–42 · Predict a bottleneck, then test it

Independent workers feed a bounded rolling queue. Allow a ready batch in
the same window to move ahead while retaining its identity. Fixed pages
protect against unbounded memory. When the complete long-stage chain is
known, pack logical positions under the original byte limit. A host slot
stays leased until its data are copied. The next batch transfers from pinned
host memory on another stream while the current batch trains. Account for
exposed wait once. Do not add the entire overlapping copy duration again.

For the variable Stage A trial, 12,000 / 108.381 = 110.72 tables/s after
initial fill. Charging the 32.112 s initial fill drops that to roughly
85.41 tables/s before other overhead. A deeper queue amortizes startup.
It cannot cover a permanent deficit. At 425 tables/s demand and 143 tables/s
supply, a hypothetical 3,000-table buffer runs dry in 10.64 s.

Contrast that calculation with the paced maximum-shape tests. At the
50% target the generator and real transfer path were paced at 9.984,
1.264 and 0.365 tables/s. The observed waits were 3.59%, 1.65% and
1.09% respectively. A timer stood in for model computation. These are
supply tests. They do not measure achieved GPU MFU.

Now open [the live intervals](../../../graph-supply/gate-live.csv).
Sum useful operations and elapsed seconds across stages before dividing.
The arithmetic average of stage percentages gives the wrong answer.

- Dense BF16 MFU = useful FLOPs / (312 × 10¹² × elapsed seconds).
- Live input wait = (time waiting for input + exposed transfer time) /
  measured elapsed time.
- The [live summary](../../../graph-supply/gate-summary.csv) gives
  28,690,839,219,493,248 FLOPs over 962.345 s, or 9.56% MFU.
  Waiting cost 0.515 s. Eliminating that wait gives only 9.561%.
- At 4,096 × 512 the 30% target allows about 167 ms for a table.
  Measured forward and backward Flash kernels already took about 236 ms.
  The next experiment should reduce dominant computation on identical
  inputs. A larger queue alone cannot make up the difference.

## Minutes 42–55 · Sign or stop

Draw a line between operational reservations, observed wall time, a
forecast and a provider invoice. The final qualification used a modeled
reservation of $1.98683208. This is separate from previous optimization
attempts and from any full-training forecast.

Use 50 million accepted tables across the three stages. For each stage,
price the sum of active learner time, uncovered waits and startup costs,
including refills and recovery. Multiply by the combined per-second rate
for the GPU, physical CPU cores and GiB of host RAM. Reserve 10% of the
gross budget by dividing the subtotal by 0.90. A $1,250 cap permits
$22.50 per million tables before reserve. A $900 cap permits $16.20.
For a matched-load sensitivity analysis, repeat with 10% and 20% slower
producer service and re-evaluate wait. Inspect the
[decision and its supporting cases](../../../graph-supply/decision.md).

An acceptable answer names the workload, distinguishes measurements from
simulations, counts functions and draws, reports the worst wait, checks
parity and flags every refusal. The decision for these measurements is to
hold. No budget forecast can turn the failed utilization check into a pass.

**Recovery drill.** Freeze all three stage counts and the master seed at
the start. Compare synthetic holdouts against a step-zero baseline per head.
Exercise nonfinite loss, a sustained gradient spike, damaged newest checkpoint,
changed tensor bytes, missing overflow evidence and a changed B allocation.
Restore the previous complete pair. Match order, grants within each window,
input digests, optimizer state and validation. Worker completion can interleave
across windows. Each window must preserve its own grant order. See
[the safeguards](../../../graph-supply/stability.md) and
[the input audit](../../../graph-supply/receipts.md).

## Optional extension · What changes the bill?

Give the class the three rows in the
[revised forecast](../../../graph-supply/decision.md). Cover the totals
and ask which of the following changes they would keep.

1. **Check the denominator.** At 25k the original sampler put only
   30.81% of typed binary tasks in the required minority range. After
   assigning this requirement to slots, the corresponding value was
   56.94%. Have learners find the 41,220 refusals in the
   [service ledger](../../../graph-supply/matched-service.csv).
   Dropping these timings would understate worker time by 67.13%.
2. **Fit more jobs in the same bytes.** Draw 128 empty boxes. Filling
   each with 104 MiB requires 13 GiB. Most groups need much less. Give
   every box a small common region and give each oversized group its
   own region. Try each distinct aligned payload as the common size,
   including zero. The [largest B file](../../../graph-supply/staging-peaks.csv)
   used 2.97 GiB. Ask why this number alone cannot predict process RSS.
3. **Change the order of work.** A 6,558 × 318 rare task required 32
   proposals. Let it start earlier based only on its declared width and
   balance requirement. Each worker must still attempt proposals in
   order. With 56 cores the [queue replay](../../../graph-supply/priority-cost.csv)
   estimates a fall from 4.97% to 2.04% wait. Real workers may win
   different overflow addresses, so record the grants as well as seeds.
4. **Compare the clocks.** A 20% increase in billed duration raises
   the fixed allocation from $1,134 to $1,356. A learner taking 20%
   longer per step may need fewer producers. The
   [resized alternative](../../../graph-supply/packed-combined-hosts.csv)
   comes to $1,245. Ask what must be measured before deciding to
   release CPU cores. Now slow the workers too and recover $1,366.
5. **Account for reuse.** In [48 compatible groups](../../../graph-supply/draws.md)
   the same 145 slots cost 880 CPU seconds with independent fits and
   380 with up to four draws. The second sample contains only 57 fits.
   Ask why multiplying the entire training bill by 380/880 would be
   misleading. Require a learning-quality comparison before extending
   this optimization to either long stage.

Finish by asking which result would change the decision to launch.
The answer needs both a measured improvement to learner compute and a
live check on the revised input distribution. A simulated saving cannot
establish either one.
