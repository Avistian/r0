# Reproduce the CPU and A100 evidence

Start from the root of the generator branch. Its parent is the final
head of #426, `d2ff1d46fa5be0738264b208fcdbc0cdcc3fa328`. The branch
does not change that PR. The historical numbers refer to the revision
of **each** trial, including rejected trials. The table summaries and
their SHA-256 digests are retained here. The data rows, compressed logs
of individual attempts and large snapshots stay outside the repository.

## 1. Check what is available locally

The [producer instructions](../../../scripts/graph_supply/README.md)
specify the pinned source checkout, adjacent archive, packages, CPU
threads and C compiler. Use your existing verified copy. No inference
checkpoints are needed. The graph worker must start in a fresh process
with the prior's dependencies already installed. An environment that can
run the r0 unit tests alone may lack those packages.

The commands below use Bash, a fresh output directory and Python 3.12.
Set `UPSTREAM` to the verified source folder and `PRIOR_PYTHON` to
the isolated prior interpreter. Leave the project interpreter on
`PATH` for the CPU learner and audit tools. These procedures are local
and make no submissions.

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/scripts/mixture366:$PWD/scripts/mixture367"
export PYTHONPATH="$PYTHONPATH:$PWD/docs/verification/issue367/tabicl"
D="$PWD/docs/verification/graph-supply"
R="$(mktemp -d)"
python -BP - "$D" <<'PY'
import csv, hashlib, sys
from pathlib import Path
root = Path(sys.argv[1])
seen = set()
for manifest in sorted(root.glob("files*.csv")):
    with manifest.open() as stream:
        for record in csv.DictReader(stream):
            name = record["file"]
            data = (root / name).read_bytes()
            assert name not in seen and len(data) == int(record["bytes"])
            assert hashlib.sha256(data).hexdigest() == record["sha256"]
            seen.add(name)
assert seen == {p.name for p in root.iterdir()
                if p.suffix in {".csv", ".jsonl", ".html"} and not p.match("files*.csv")}
print("Verified", len(seen), "local artifacts")
PY
```

This checks retention and file integrity only. Inspect the failed
controls as well as the [paired results](parity-checks.md). A raw
receipt hash cannot establish utility, billing or production readiness.

## 2. Repeat a profile or the complete input plan

The first set runs locally with one worker. Start with low repetition
counts to confirm the environment. The original measurements used the
sample sizes in the [profile](families.md) and [parity](parity-checks.md)
reports. A local repetition gives new timings. Keep timeouts, memory
limits and ordinary refusals in every denominator.

```bash
"$PRIOR_PYTHON" -s -BP -m graph_supply.profile --workers 1 --repeat 1 \
    --upstream "$UPSTREAM" > "$R/profile.jsonl"
"$PRIOR_PYTHON" -s -BP -m graph_supply.parity --workers 1 --repeat 1 \
    --rows 4096 10000 10240 25000 60000 --upstream "$UPSTREAM" > "$R/parity.jsonl"
"$PRIOR_PYTHON" -s -BP -m graph_supply.equal --workers 1 --repeats 2 > "$R/equal.jsonl"

python -BP -m graph_supply_audit.curriculum --inventory "$D/inventory.csv" \
    --seed 3670001 --recipe C128M6 --jobs 1 --chain-width 3 --later-width 3 \
    --out "$R/layout"
sha256sum "$R/layout/windows.jsonl"
cmp "$R/layout/schedule.csv" "$D/schedule-masked.csv"
```

The [plan hash](chain-check.csv) is fixed. The schedule command expands
50M positions into actual shape groups. It does not generate 50M tables.
Run it again in another directory with `--later-width 1` to check the
two layouts agree.

## 3. Generate complete local streams

The following operations can take hours. The masked control and the
screened trial consume identical scheduled groups but can accept
different graphs. The latter is a prospective **audit** of a candidate
input policy. Neither command starts an optimizer. Staging requires a
writable temporary file system with room for the producer pages.
Running the commands separately limits memory pressure.

```bash
"$PRIOR_PYTHON" -s -BPu -m graph_supply_audit.soak --upstream "$UPSTREAM" \
    --windows "$R/layout/windows.jsonl" --window-recipe C128M6 \
    --workers 5 --pages 96 --out "$R/long-masked"
"$PRIOR_PYTHON" -s -BPu -m graph_supply_audit.screened --upstream "$UPSTREAM" \
    --plan-file "$R/layout/windows.jsonl" --out "$R/long-screened"
for stage in B C
do
    for part in initial heavy tail
    do
        "$PRIOR_PYTHON" -s -BPu -m graph_supply_audit.later --upstream "$UPSTREAM" \
            --layout "$R/layout" --audit "$D" --stage "$stage" --mode "$part" \
            --workers 3 --out "$R/$stage-$part"
    done
done
```

For the 10,000-table controls, use `graph_supply_audit.soak` with
`--cycle C128` or `--cycle C128M6` in place of both window arguments,
two workers and 96 pages. Repeat a cycle with
`--repeat "$R/first/supply.jsonl.gz"` and a new output directory to
enforce the original grant and delivery order. Use
`graph_supply_audit.screened` without `--plan-file` for the corresponding
short screened cycle. Every address, grant and admitted slot stays in
the trace. Replay can fail on another CPU instruction set. Never
silently substitute the next candidate on a replay mismatch.

## 4. Check selection and the cost of refusals

To replicate the quality control, `BANK` must hold the original synthetic
#367 bank and its matching redraw and search manifests. The
[observation audit](observation.md) describes the checks. No real
development panel is needed. The following example assumes a short
screened trial in `$R/short`. Run the same pair on the unscreened
masked cycle for the reference comparison.

```bash
"$PRIOR_PYTHON" -s -BPu -m graph_supply_audit.contexts --upstream "$UPSTREAM" \
    --trace "$R/short/supply.jsonl.gz" --out "$R/prefixes"
python -BPu -m graph_supply_audit.quality_cycle --root "$BANK" \
    --trace "$R/short/supply.jsonl.gz" --contexts "$R/prefixes" --out "$R/signal"
```

The [retrospective redraw](signal.md) first runs
`graph_supply_audit.shortcuts` with the same four arguments and its own
output on the unscreened cycle. Then
`graph_supply_audit.replacements` takes the shortcuts directory, the
trace and either an upstream source for generation or an existing
redraw directory to audit. That check uses extra addresses outside
the campaign. The later prospective check uses the ordinary slot
counter, so even unflagged tasks on affected draw chains can change.

## 5. Recompute the rates and dollar amounts

This step requires the original measurement packets. Each
[successful A100 receipt](a100-packets.csv) names the phase and the
digest of its measurements file. `graph_supply_audit.accelerator`
takes the 39 successful packet directories followed by `--out` and
a fresh path. It reads no hosted state. Compare the resulting CSVs
with this directory. The [failed trials](rejected.csv) need their
own retained evidence. Their work remains charged against test
reservations.

For the next commands, `PACKETS` is a directory whose subdirectories
are named by phase, each holding its original `measurements.jsonl`.
The local B and C directories refer to the blocks produced in step 3.
They must agree with their own proposal logs. The historical packets
are immutable.

```bash
for pair in B-long25 C-long60
do
    stage=${pair%-*}
    phase=${pair#*-}
    python -BPu -m graph_supply_audit.later_wait --workers 3 \
        --audit "$D" --layout "$R/layout" --phase "$phase" \
        --reference-path "$PACKETS/$phase/measurements.jsonl" \
        --initial "$R/$stage-initial" --heavy "$R/$stage-heavy" \
        --tail "$R/$stage-tail" --out "$R/$stage-clocks"
done
```

For Stage A, the [host calibration](queues.md) uses `contextA`,
`contextA2` and `linked`, in that order. Keep the two unmasked cycles
under `$R/control` and `$R/repeat`, and the ordinary masked cycle
and its replay under `$R/masked` and `$R/masked-repeat`. Use
`graph_supply_audit.mask_projection` to build the `cycle-controls.csv`
containing those original trace hashes. Set `$R/unfiltered-signal`
and `$R/redraw` to the unscreened quality and redraw output directories.

```bash
python -BPu -m graph_supply_audit.mask_projection --audit "$D" \
    --schedule "$R/layout/schedule.csv" --control "$R/control/supply.jsonl.gz" \
    --original "$R/masked/supply.jsonl.gz" --repeated "$R/masked-repeat/supply.jsonl.gz" \
    --out "$R/mask-cost"
python -BPu -m graph_supply_audit.queue_price --audit "$D" --layout "$R/layout" \
    --control "$R/control/supply.jsonl.gz" --repeat "$R/repeat/supply.jsonl.gz" \
    --inline "$R/short/supply.jsonl.gz" --controls "$R/mask-cost" \
    --signal "$R/unfiltered-signal" --redraw "$R/redraw" \
    --paths "$PACKETS"/{contextA,contextA2,linked}/measurements.jsonl \
    --folder "$R/long-screened" --out "$R/A-clocks"
python -BPu -m graph_supply_audit.schedule_cost --audit "$D" --layout "$R/layout" \
    --early-cost "$R/A-clocks" --mid "$R/B-clocks" --end "$R/C-clocks" \
    --out "$R/combined"
```

Generating fresh CPU observations changes clocks and may change exact
admissions. A forecast built with those receipts is a new projection.
It cannot replace the original as a measured GPU result. The
[checkpoint rehearsal](stability.md) and [Step 0f gate](qualification.md)
describe separate checks before any training campaign.

## 6. Reconstruct the support comparisons

The long control used the earlier arithmetic at
`bd2ec0d803c07213d50561bc4ce112f0154a25ab`. The reconstruction used
`b6fade5d70e5faeb43227365c6d910c643e41f2f`, the last audit revision
before the refill and price changes and the routing guard. The screened
stream used `864ac6178bf61298c12cdfdc80a256489a71d4f3`. These commits
are in the generator branch. Use `git archive` into separate local
directories to keep source snapshots apart. Run Python with `-P`
and a snapshot-specific search path. The row data and upstream package
stay outside those snapshots.

The control needs its old plan. Set `OLD_SRC` to the archive of the
reconstruction revision and `SCREEN_SRC` to the screened archive.
The control generation below uses `GENERATE_SRC` at the original control
commit. The screened input is the step 3 output generated at its source
revision. The old and guarded plans have different hashes. The earlier
control is retained for comparison. Regenerating the unfiltered stream at
today's revision produces a new control.

```bash
use_snapshot() {
    export PYTHONPATH="$1/scripts:$1/scripts/mixture366:$1/scripts/mixture367:$1/src"
    export PYTHONPATH="$PYTHONPATH:$1/docs/verification/issue367/tabicl:$D"
}
use_snapshot "$OLD_SRC"
python -BP -m graph_supply_audit.curriculum --inventory "$D/inventory.csv" \
    --seed 3670001 --recipe C128M6 --jobs 1 --chain-width 3 --out "$R/layout-old"
cmp "$R/layout-old/schedule.csv" "$D/previous-schedule-masked.csv"
use_snapshot "$GENERATE_SRC"
"$PRIOR_PYTHON" -s -BPu -m graph_supply_audit.soak --upstream "$UPSTREAM" \
    --windows "$R/layout-old/windows.jsonl" --window-recipe C128M6 \
    --workers 5 --pages 96 --out "$R/old-control"

check_sample() {
    "$PRIOR_PYTHON" -s -BPu "$D/rebuild_sample.py" --upstream "$UPSTREAM" \
        --plan "$2/windows.jsonl" --trace "$3/supply.jsonl.gz" \
        --variant "$1" --out "$R/prefixes-$1"
    python -BPu "$D/scan_sample.py" --root "$BANK" --folder "$R/prefixes-$1" \
        --plan "$2/windows.jsonl" --trace "$3/supply.jsonl.gz" \
        --variant "$1" --out "$R/sample-$1"
}
use_snapshot "$OLD_SRC"
check_sample control "$R/layout-old" "$R/old-control"
use_snapshot "$SCREEN_SRC"
check_sample screened "$R/layout" "$R/long-screened"
python -BP "$D/pair_sample.py" --control "$R/sample-control" \
    --screened "$R/sample-screened" --out "$R/samples"
python -BP "$D/compare_supply.py" --control "$R/old-control" \
    --screened "$R/long-screened" --out "$R/services"
```

For the short comparison, use the same commands as step 4, once
per policy. The [four-permutation check](screen_challenge.py) uses
`--bank "$BANK" --root "$R" --out "$R/challenge"`. Under that root use
the following directory names or local symbolic links.

| Contents | Original | Screened |
| --- | --- | --- |
| Supply trace with ordinary masks | `cpuM6` | `screened1` |
| Reconstructed contexts | `qaCtx1` | `qaCtxScreened` |
| Paired scores with receipts | `signal1` | `signal2` |

This extra comparison requires both 10,000-table streams. The
disjoint slices within a task reuse its labeled support. They cannot
provide fresh query labels or an estimate of test-set skill.

## 7. Check binary balance and change staging depth

Continue in the shell from step 6 with the same output locations.
Return to the branch version for these checks.
The [binary audit](balance.md) covers typed binary tasks after Stage A.
The earlier live A100 records used the natural long-stage sampler.
The balanced alternative is a local CPU check. Neither the requested
class share nor the page count affects the number of training tables.

```bash
use_snapshot "$PWD"
python -BP "$D/quota_check.py" --plan "$R/layout/windows.jsonl" --output "$R/quotas.csv"
cmp "$R/quotas.csv" "$D/typed-quotas.csv"
for pair in B-long25 C-long60
do
    stage=${pair%-*}
    phase=${pair#*-}
    for part in initial heavy tail
    do
        "$PRIOR_PYTHON" -s -BPu -m graph_supply_audit.later --upstream "$UPSTREAM" \
            --layout "$R/layout" --audit "$D" --stage "$stage" --mode "$part" \
            --workers 3 --balanced --out "$R/matched-$stage-$part"
    done
    python -BPu -m graph_supply_audit.later_wait --workers 3 --balanced \
        --audit "$D" --layout "$R/layout" --phase "$phase" \
        --reference-path "$PACKETS/$phase/measurements.jsonl" \
        --initial "$R/matched-$stage-initial" --heavy "$R/matched-$stage-heavy" \
        --tail "$R/matched-$stage-tail" --out "$R/matched-$stage-clocks"
done
for policy in natural matched
do
    args=()
    prefix=""
    if [[ $policy == matched ]]
    then
        args=(--balanced)
        prefix="matched-"
    fi
    checks=()
    for stage in B C
    do
        for part in initial heavy tail
        do
            checks+=(--local "$stage" "$policy-$stage-$part" "$R/$prefix$stage-$part")
        done
    done
    python -BP "$D/balance.py" --audit "$D" "${args[@]}" "${checks[@]}" \
        --linked "$PACKETS/linked/measurements.jsonl" \
        --long25 "$PACKETS/long25/measurements.jsonl" \
        --long60 "$PACKETS/long60/measurements.jsonl" --out "$R/$policy-counts.csv"
    for pages in 16 48
    do
        python -BPu -m graph_supply_audit.schedule_cost --audit "$D" --layout "$R/layout" \
            --early-cost "$R/A-clocks" --mid "$R/${prefix}B-clocks" --end "$R/${prefix}C-clocks" \
            --pages "$pages" "${args[@]}" --out "$R/$policy-$pages"
    done
done
```

All supply traces here were generated at 16 pages. The 48-page
scenarios simulate additional buffering using those traces. Each
scenario has to pass its own wait and cost checks. The page comparison
does not measure RAM use or transfer latency at the larger allocation.

## 8. Separate height experiments from actual training

Use the [height study](height.md) to compare three laws. The two
variants share addresses, so their outputs cannot be added to the main
training counts. The original height tests use the code at
`44a0a50285e83b92ea7deec0bffe60069c587c5a`. Set `HEIGHT_SRC` to a
local extraction of that revision. The test scripts read the pinned
source through `PYTHONPATH` and write only into new directories.

```bash
use_snapshot "$HEIGHT_SRC"
python -BPu -m graph_supply_audit.window_wait --audit "$D" \
    --paths "$PACKETS"/{contextA,contextA2,linked}/measurements.jsonl \
    --control "$R/control/supply.jsonl.gz" --cycle "$R/mask-cost" \
    --trace "$R/long-screened/supply.jsonl.gz" --recipe C128M6 \
    --plan "$R/layout/windows.jsonl" --out "$R/clock-fit"
for lower in 1024 512
do
    python -BP "$D/high_stage.py" plan --workers 5 --lower "$lower" \
        --folder "$R/shape-$lower"
done
cmp "$R/shape-1024/high-plan.csv" "$D/high-plan.csv"
cmp "$R/shape-512/high-plan.csv" "$D/middle-plan.csv"
for lower in 1024 512
do
    "$PRIOR_PYTHON" -s -BPu "$D/high_stage.py" generate --workers 5 \
        --lower "$lower" --declared "$R/shape-$lower" --upstream "$UPSTREAM" \
        --folder "$R/supply-$lower"
    python -BP "$D/high_stage.py" replay --workers 5 --lower "$lower" --audit "$D" \
        --declared "$R/shape-$lower" --supply "$R/supply-$lower" \
        --fit "$R/clock-fit" --early "$R/A-clocks" --folder "$R/results-$lower"
done
```

For two independent checks on the published figures, use the original
CSV files and the regenerated layout. The [cost calculator](check_prices.py)
uses rational arithmetic and no project imports. The [mean capacity
calculation](service_limits.py) starts from actual per-role service
cost and the declared workloads, omitting queues and refills.

```bash
python -BP "$D/check_prices.py" "$R/layout/windows.jsonl" "$D"
python -BP "$D/service_limits.py" "$D" "$R/limits.csv"
cmp "$R/limits.csv" "$D/service-limits.csv"
```
