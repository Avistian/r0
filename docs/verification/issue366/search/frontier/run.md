# Reproduce the coverage frontiers

Use the [four-panel environment](../robust/run.md) with its output R as B.
Run the [difficulty experiment](../difficulty/run.md) and
[column experiments](../difficulty/ablation.md) in D. Keep the same
thread limits, pinned upstream checkout, local caches and file variables.
The synthetic ranking uses only generated records. The external audit
requires the existing inputs for all sources.

```bash
set -eu
S=scripts/mixture366
F=$(mktemp -d)
echo "$F"
python "$S/frontier_synthetic.py" "$D" "$B" "$F"
python "$S/upstream.py" "$UP" "$F/native" --start 58848 --count 7200 --workers 7
python "$S/frontier_repeat.py" "$F"
python "$S/frontier_witness.py" "$F"
python "$S/frontier_witness.py" "$F" --external "$LAB_CACHE" "$CACHE" "$CLS" "$REG" "$ARENA"
python "$S/frontier_external.py" "$D" "$B" "$F" "$LAB_CACHE" "$CACHE" "$CLS" "$REG" "$ARENA"
python "$S/frontier_extend.py" "$D" "$F/extended"
mkdir "$F/full"
for seed in 36710 36720 36730 36740; do
  cp "$F/external-$seed.csv" "$F/synthetic-$seed.csv" "$F/full/"
done
python "$S/frontier_synthetic.py" "$F/extended" "$B" "$F/full" --extension
python "$S/frontier_challenge.py" "$F"
python "$S/frontier_external.py" "$F/extended" "$B" "$F/full" "$LAB_CACHE" "$CACHE" "$CLS" "$REG" "$ARENA" --extension
python "$S/frontier_save.py" "$F/full"
python "$S/frontier_check.py" "$F/full"
python "$S/frontier_view.py" "$F/full/frontiers" "$F/coverage.html"
```

Open coverage.html offline. Switch between four and six panels, then
between mean, minimum and passing views. Export the filtered rows and
compare to the CSVs in full/frontiers. The ungated full table retains
every recipe and all 15 membership flags. The six-panel passing views
must be empty. File creation is exclusive. New timing and receipt hashes
can differ, so compare scores, identities and membership on reruns.

The initial visible search used the two later panels without the old
catalogue variants. Its [selection](selection.json) hashes refer to
the initial synthetic CSVs. The extension adds 120 catalogue proposals
per panel and reconstructs alternative responses on the same addresses.
The [new shortlist](challenge.json) uses the expanded files under full.
Seeds 36770 and 36780 use schedule offsets 55248 and 58848. Add 3600
to get the first anchor address, 4800 for native and 6000 for candidates.
Each block contains 1,200 consecutive inputs. Replay reconstructs the
visible choices and checks identities, rejection reasons and decisions.
The response challenge independently checks incumbent identities for
the affected families before replacing their laws. Its worker times
mix reused and new measurements and cannot rank production cost.

## Read the recipe IDs

Use the [base slots](../weighted/incumbent.json) and
[response laws](../robust/run.md) for none, plus6 and balanced6.
The [split](../robust/tasks.json) uses separate classification and
regression assignments. The [noise settings](../difficulty/run.md)
have their own seven-digit code. Features and noise are the two
[crossed controls](../difficulty/ablation.md).

For visible, read the five digits in additive, quadratic, periodic,
soft-routing and partition order. Graph and factor stay fixed. Zero
keeps the previous law, two regenerates narrow targets from the exposed
columns, and four uses up to four columns selected by context distinct
counts before generating the target. Odd digits additionally apply
masking or quantization on the separate eligible addresses. The unchanged
visible policy represents none/2212110 and difficulty/0000000 once.
