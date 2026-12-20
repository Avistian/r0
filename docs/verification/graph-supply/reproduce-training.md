# Verify the candidate training settings

These checks complement the [profile and A100 instructions](reproduction.md).
Use the same project dependencies, pinned prior and one CPU thread per
process. Supply a new working directory `$W` for outputs and use `$D`
for this verification directory. Set `PYTHONPATH` to include `src`,
`scripts`, `scripts/mixture366`, `scripts/mixture367`, `$D` and
`docs/verification/issue367/tabicl`, with the chosen revision first.
The CPU commands do not call the Modal client.

## Expand all 50M positions

Start from revision `864ac6178bf61298c12cdfdc80a256489a71d4f3` for
the guarded shape plan. Use `a8d78a70a1013fbd891f86e37ebc5a96c6a7359d` for
the [balance-only plan](balanced-schedule.csv) and
`48ef2c6debde66a66c776b75062ad8fab3b0d3cc` for the
[measured batch plan](training-schedule.csv). Enabling the support
screen additionally requires revision
`a2de7e167c3516dd29d4c74ca7422361131e8901`. Rebuild the plans at
the last revision using the switches below. Compare the resulting
digests with the [independent comparison](plan-comparison.csv).

```sh
expand_training_inventory() {
  output_name="$1"
  shift
  python -BP -m graph_supply_audit.curriculum \
    --inventory "$D/inventory.csv" --seed 3670001 --jobs 1 \
    --recipe C128M6 --chain-width 3 --later-width 3 \
    --out "$W/$output_name" "$@"
}
expand_training_inventory base
expand_training_inventory balanced --balanced
expand_training_inventory measured --balanced --measured
expand_training_inventory screened --balanced --measured --screen
python -BP "$D/compare_plans.py" "$W/base/windows.jsonl" \
  "$W/balanced/windows.jsonl" "$W/measured/windows.jsonl" "$W/plans.csv"
python -BP "$D/bind_screen.py" "$W/measured/windows.jsonl" \
  "$W/screened/windows.jsonl" "$W/versions.csv"
```

All four runs plan training positions only. They do not generate the
corresponding 50M tables. The last two flags activate independent
behavior. A measurement of the support check has no bearing on the
accuracy of the GPU memory estimate.

## Verify the online support check

The [control and screened reconstructions](robustness.md) and their
parent traces are required for the exact comparison below. Use the
original local artifacts for this replay. A fresh CPU run may change
timing, the final speculative responses, overflow grants and selected
addresses. The two helpers bind the original digests so an unrelated
trace cannot silently stand in for the one used in this experiment.

```sh
python -BP "$D/compare_screen.py" \
  "$CONTROL_SUPPORT" "$CONTROL_TRACE" "$SCREENED_SUPPORT" "$SCREENED_TRACE" \
  "$W/rule-comparison.csv"
python -BP "$D/replay_screen.py" "$SCREENED_TRACE" "$UPSTREAM" "$W/online"
```

The online replay requests the original first 40,000 slots with five
workers, the measured batch settings and 96 host pages. It takes the
saved grants for the first window only, without drawing a new address
if one is missing. Compare all consumed attempts by group, slot and
attempt number. Check every group digest, ordered address list and
normalization. A late unused speculative response is still charged but
its arrival need not match. To run a **fresh** chain, use the CPU
[launcher example](../../../scripts/graph_supply/README.md) with
the screened plan. It does not need saved synthetic tensors.

## Repeat the full-width checks

Use the `use_snapshot` shell function from the
[profile instructions](reproduction.md). Keep a separate source
tree for each revision below. Set `PROFILE_PACKET` to the original
CPU profile's measurements file, identified by SHA-256 in
[the CPU receipts](packets.csv). Changing machines changes timings
and can also change the values generated for a seed. Use fresh output
names for this run.

```bash
local_evidence_tree() {
    local revision="$1"
    local folder="$W/pin-$revision"
    mkdir "$folder"
    git archive "$revision" src/r0 scripts/graph_supply scripts/graph_supply_audit \
        scripts/mixture366 scripts/mixture367 docs/verification/issue367/tabicl \
        | tar -xf - -C "$folder"
    use_snapshot "$folder"
    export PYTHONPATH="$PYTHONPATH:$D"
}
isolate=(--workers 1 --timeout 900 --memory 4096)
local_evidence_tree d4518cfd08f0dfc74fa12ae7b957d473cdfbf165
"$PRIOR_PYTHON" -s -BPu -m graph_supply.equal --repeats 2 "${isolate[@]}" > "$W/v5.jsonl"
local_evidence_tree ccb0b38209b48d178e1af6439bbaa991912864e8
"$PRIOR_PYTHON" -s -BPu -m graph_supply.profile --repeat 4 --upstream "$UPSTREAM" \
    "${isolate[@]}" > "$W/mechanisms.jsonl"
"$PRIOR_PYTHON" -s -BPu -m graph_supply.parity --repeat 4 --upstream "$UPSTREAM" \
    --rows 4096 10000 10240 25000 60000 "${isolate[@]}" > "$W/paired.jsonl"
local_evidence_tree 157a62058cfe927b060bd76420ab5eb3b8c69f79
"$PRIOR_PYTHON" -s -BPu -m graph_supply.equal --repeats 2 "${isolate[@]}" > "$W/v6.jsonl"
python -BP "$D/verify_width.py" --previous "$W/v5.jsonl" --current "$W/v6.jsonl" \
    --original "$PROFILE_PACKET" --measurements "$W/mechanisms.jsonl" \
    --paired "$W/paired.jsonl" --receipts "$D" --out "$W/current"
```

The [repeat](recent-comparison.csv) checks 180 pairs. The
[expanded panel](parity-checks.md) has additional cases. The new
per-family [local measurements](recent-equal.csv) and [cross-host
differences](equal-hosts.csv) answer different questions.

## Follow the same schedule through a loss of state

```bash
local_evidence_tree 86de02963af4c417330d7eae28521c98f0117315
python -BP -m graph_supply_audit.curriculum \
    --inventory "$D/inventory.csv" --seed 3670001 --jobs 1 \
    --recipe C128M6 --chain-width 12 --later-width 3 \
    --balanced --measured --screen --out "$W/twelve"
cmp "$W/screened/windows.jsonl" "$W/twelve/windows.jsonl"
cmp "$W/screened/schedule.csv" "$W/twelve/schedule.csv"
"$PRIOR_PYTHON" -s -BPu "$D/short_chain.py" "$UPSTREAM" "$W/inputs"
"$PRIOR_PYTHON" -s -BPu "$D/short_chain.py" "$UPSTREAM" "$W/inputs" --repeat
local_evidence_tree db9411cf22f4346689c58907bb5aa5731302770e
python -BPu "$D/verify_cursors.py" "$W/twelve" "$W/all-cursors"
python -BPu "$D/short_train.py" "$W/inputs" "$W/restart"
```

The cursor exercise uses the full set of **planned** windows. The
separate test of optimizer recovery uses twelve **shortened** windows
of 200 tables each. It generates every input twice in the second
half. The first run uses two workers and the second uses one. Use the
original address grants and ordered batch receipts for replay. The
small CPU networks, injected clock and shortened windows keep this a
recovery test. They do not measure throughput.

## Check the proposed provider inputs offline

Use the actual local CPU traces from steps 3 and 7 of the
[profile instructions](reproduction.md). There is no provider call.
The comparison is against the planned sampler and attested source
settings. It cannot certify GPU speed or memory.

```bash
local_evidence_tree d12ec148cf68a2377827722ef517deb780c782fc
python -BP "$D/scheduled_profiles.py" --plan "$W/twelve" --out "$W/dry" \
    --control "$R/long-screened" --b "$R/matched-B-initial" --c "$R/matched-C-initial"
```

## Recompute refills and the two independent clocks

Continue after steps 5 through 8 in [the main instructions](reproduction.md).
Use the same unmasked control traces, selection costs, host calibration
and linked A100 timings. To check the published screening bill, supply
the historical trace matching the [queue receipt](queue-inputs.csv).
A fresh run needs an internally consistent new set of calibration and
cost files.

```bash
use_snapshot "$PWD"
export PYTHONPATH="$PYTHONPATH:$D"
python -BP "$D/screen_bottleneck.py" "$R/long-screened" "$R/clock-fit" "$W/work"
for task in refill independent_clocks
do
    python -BPu "$D/$task.py" --audit "$D" --layout "$R/layout" \
        --control "$R/control/supply.jsonl.gz" --repeat "$R/repeat/supply.jsonl.gz" \
        --inline "$R/short/supply.jsonl.gz" --controls "$R/mask-cost" \
        --signal "$R/unfiltered-signal" --redraw "$R/redraw" \
        --paths "$PACKETS"/{contextA,contextA2,linked}/measurements.jsonl \
        --folder "$R/long-screened" --rates "$R/A-clocks" --out "$W/$task"
done
python -BP "$D/check_refills.py" "$W/twelve/windows.jsonl" "$D" "$D"
python -BP "$D/check_clocks.py" "$W/twelve/windows.jsonl" "$D" "$D"
python -BP "$D/combined.py" "$R/layout/windows.jsonl" "$W/twelve/windows.jsonl" \
    "$D" "$W/combined"
```

The last three commands use the **published CSV files**. They let a
reader check the arithmetic from the two shape plans without rerunning
a CPU generator or possessing any private training or test data.

## Recheck the test move and the short minority example

Run [the test move check](verify_move.py) at the root of a repository
containing revision `5170832bc63308ab6fcd48b3319aa17814c18e70` and
its immediate parent. It counts every `test_` function under the three
Graph Supply test locations, including its decorators, argument list and
body. It ignores file path and source locations. Both multisets contained
416 identical functions. The comparison says nothing about fixture
discovery. Exercise the relocated tests separately.

For the [minority example](balance.md), the isolated prior interpreter
must be able to import the verified pinned prior. Use the same guarded
shape plan as in step 2 of the [main procedure](reproduction.md).
Within each initial B and C window, visit the first eight typed binary
slots in increasing slot order. Use the requested tags, including
the scaled minimum counts, and the original 2,048-attempt limit. The
script stops if a requested slot cannot be filled. This dedicated
example has its own overflow ledger and does not contribute to any
throughput metric.

```bash
python -BP "$D/verify_move.py"
local_evidence_tree 155ff2c2dfc6d14f98cc5e1400a05edc6a74819a
"$PRIOR_PYTHON" -s -BPu "$D/balance_smoke.py" "$UPSTREAM" "$R/layout" "$D"
```

The [16 original decisions](minority-smoke.jsonl) include each
preceding refusal. Count one more attempt than refusals on every
line. A fresh run can be compared on the same host by filtering the
script's output to JSON lines.

## Repeat the campaign guard check

Use the source trees and paths from the preceding exercises. Start a
fresh directory for each generated output. The second restart drill uses
the same input tape as the first, with the optimizer limit set from
specialist table counts before observing arrival order.

```bash
local_evidence_tree b57082e22293316b5bf95b0fb455998654d0f133
python -BP "$D/specialist_limits.py" "$W/twelve/windows.jsonl" "$W/bounds"
python -BPu "$D/verify_cursors.py" "$W/twelve" "$W/guarded-cursors"
cmp "$W/all-cursors/optimizer-inventory.csv" "$W/guarded-cursors/optimizer-inventory.csv"
python -BPu "$D/short_train.py" "$W/inputs" "$W/table-restart" --table-limits
```

[The specialist check](specialist_limits.py) sums the count of tables
and the per-window ceiling of that count divided by 128 separately for
both tasks. A shortened window uses a target of 64 for the recovery test.
That test requires the two final validations to cover every position,
both optimizers to reach 10% of peak, and the repaired checkpoint to
verify the digest of its journal. The training history exercises a
different cosine clock from the historical fixed-update control.

## Check the longer queues and the host selection

Use the local directories for the natural and matched trials from
[the generation procedure](reproduction.md). Keep their measurement
packets and the corresponding timing extracts together. The original
A100 timings anchor both scenarios. The changed population has no
matching A100 run.

```bash
use_snapshot "$PWD"
export PYTHONPATH="$PYTHONPATH:$D"
for stage in B C
do
    phase=long25
    if [[ $stage == C ]]; then phase=long60; fi
    for policy in natural balanced
    do
        prefix=
        flags=()
        if [[ $policy == balanced ]]; then prefix=matched-; flags=(--balanced); fi
        base="$R/$prefix$stage"
        python -BPu "$D/long_hosts.py" --layout "$R/layout" --audit "$D" \
            --reference "$PACKETS/$phase/measurements.jsonl" --records "$base-clocks" \
            --stage "$stage" --local "$base-initial" "$base-heavy" "$base-tail" \
            --out "$W/$stage-$policy" "${flags[@]}"
    done
done
```

The following price checks need only the two reconstructed inventories
and retained CSVs. They do not authenticate the original timers. The
first combines Stage A alternatives with a fixed 20 and 16 cores. The
second recomputes the projected cost of every later host and searches
both supported page counts. It reports the preselected host combination
even when it fails. An empty choice means no host met the corresponding
wait constraint. A candidate still has to pass memory, production
throughput and model-quality checks.

```bash
python -BP "$D/allocations.py" "$R/layout/windows.jsonl" "$W/twelve/windows.jsonl" \
    "$D" "$W/host-prices"
python -BP "$D/capacity.py" "$R/layout/windows.jsonl" "$W/twelve/windows.jsonl" \
    "$D" "$W/host-options"
```

## Bind the online inputs and replay the missing half

Use the CPU inputs made by the two `short_chain.py` commands above,
including the regenerated suffix. Run the new exercise on the following
source. The older training exercise deliberately uses its original code.
The [input audit](receipts.md) explains what is eligible for promotion.

```bash
local_evidence_tree d42b5f3e977819d83c704817d409f958cbc483de
export PYTHONPATH="$PYTHONPATH:$D"
python -BPu "$D/verify_online.py" "$W/inputs" "$W/online"
python -BPu "$D/long_routing.py" "$R/layout" "$D" "$W/fit-check" \
    "$R"/B-{initial,heavy,tail} "$R"/C-{initial,heavy,tail} \
    "$R"/matched-B-{initial,heavy,tail} "$R"/matched-C-{initial,heavy,tail}
```

The routing command compares the original per-window summaries byte
for byte before counting timed fits and visible refusals. Use the
local trace directories from [generation](reproduction.md), including
each original `long-plan.csv`, `cpu-supply.csv` and `supply.jsonl.gz`.

## Measure disjoint draws on eligible long-stage groups

The [comparison](draws.md) reuses the initial matched trace to check
the fresh control's attempt sequence. Retain the original pinned Python
environment for graph generation. Repeat the command with C and the
corresponding C directory for a separate diagnostic.

```bash
local_evidence_tree b0a72fe5334f2ab14b1bd1fbce8fb4be79fe8d7e
export PYTHONPATH="$PYTHONPATH:$D"
"$PRIOR_PYTHON" -s -BPu "$D/draw_check.py" "$UPSTREAM" "$R/layout" \
    "$D" B "$R/matched-B-initial" "$W/draw-b"
python -BP "$D/draw_summary.py" "$W/draw-b/draw-pairs-b.csv"
```

Without regenerating data, run `python -BP "$D/draw_summary.py"
"$D/draw-pairs-b.csv"`. The summary uses no project or third-party imports.

## Recheck the interrupted CPU measurements

Four long-stage jobs lost their output streams during a local memory
incident. The previous commands describe a fresh, complete run. The
retained estimates instead use two full CPU receipts and four sets of
producer observations. Their paths and meanings are different.

Use the producer and auditor at `d42b5f3e977819d83c704817d409f958cbc483de`.
Supply the six original directories as `$INPUTS/balancedBInitial`,
`balancedBHeavy`, `balancedBTail`, `balancedCInitial`, `balancedCHeavy` and
`balancedCTail`. The two complete B directories include their original
group receipts. The other four contain interrupted compressed proposal
streams. The [reader](recover_service.py) consumes only complete JSON lines.
It retains a slot only when its final line records an admission. It
preserves the original grant order and remeasures missing slots from
their first attempt. Run recovery only to create a fresh ledger. Keep
the original ledger to verify the historical prices. Wall times and
grant allocation may change on a new run.

```bash
"$PRIOR_PYTHON" -s -BPu "$D/recover_service.py" "$INPUTS" "$R/layout" \
    "$D" "$UPSTREAM" "$W/service" 10
python -BPu "$D/recovered_prices.py" "$INPUTS" "$R/layout" "$D" \
    "$W/service" "$PACKETS/long25/measurements.jsonl" \
    "$PACKETS/long60/measurements.jsonl" "$D" "$W/repriced"
python -BP "$D/saved_pair.py" "$W/inputs" "$SAVED_PAIR" "$W/pair-audit"
```

The [service audit](recovered_prices.py) compares the saved prefix to
the interrupted stream before validating every worker, address,
refusal, routing score and role. It repeats the queue calculations at
16, 48 and 64 pages. It never writes a substitute delivery receipt.
The final command checks the three preserved CPU checkpoints in
`$SAVED_PAIR` from the prepared-group drill along with their event file.

The [host search](capacity.py) and [price arithmetic](check_prices.py)
can be run using only the two regenerated shape inventories and the
small CSVs here. They verify the projections given the recorded service
times. Neither claims the original timings are reproducible byte for
byte. Raw proposal ledgers, checkpoints and generated tables stay out
of the source tree.

## Replay the packed allocation search

Use the same inputs as the interrupted measurements above. The
[packed replay](packed_hosts.py) checks the selected group layouts
against the staging census and admits deeper queues only after each
chain fits. Its arithmetic verification uses the published CSVs.
The [priority exercise](priority_cost.py) compares both orders using
exactly the same per-proposal durations. The final command runs real
CPU generation on two shortened blocks with an original and repeated
input stream. Use the current branch for those two commands.

```bash
python -BPu "$D/packed_hosts.py" price "$INPUTS" "$R/layout" "$D" \
    "$W/service" "$PACKETS/long25/measurements.jsonl" \
    "$PACKETS/long60/measurements.jsonl" "$D" "$W/packed"
python -BP "$D/packed_hosts.py" verify "$R/layout/windows.jsonl" \
    "$W/twelve/windows.jsonl" "$D" "$W/packed-verified"
cmp "$D/packed-combined-hosts.csv" "$W/packed-verified/packed-combined-hosts.csv"
python -BP "$D/priority_cost.py" "$INPUTS" "$R/layout" "$D" \
    "$W/service" "$PACKETS/long25/measurements.jsonl" "$D" "$W/order"
"$PRIOR_PYTHON" -s -BPu "$D/priority_replay.py" "$UPSTREAM" "$W/priority-replay"
```

Exact reconstruction of the recorded scenario needs the original
worker clocks. For a fresh measurement first create a separate copy of
the evidence directory. Replace the matched proposal and scaling files
with the new results before running comparisons that bind their digests.
Never overwrite either the original data or the published checks.
