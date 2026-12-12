# Replay the CPU diagnostics

Start with [the previous run](../breadth/run.md). Use the same upstream source
UP, local caches, B, D, F, previous experiment A and single-thread environment.
Set PYTHONHASHSEED=0 before Python starts. The breadth script now reproduces
the corrected grid. For the historical confirmation receipts retain the
original frozen file in A and put the corrected grid, settings and context
link under C. In a clean replay set C equal to A. Keep each run separate.
Do not download inputs or use protected data.

```bash
set -eu
S=scripts/mixture366
G=docs/verification/issue366/search/effective
E=$(mktemp -d)
R=$E/width-validation
C=$A
echo "$E"
python -m unittest discover -s "$S" -p 'check_*.py'
python "$S/effective.py" "$A" "$E/review"
python "$S/transfer_split.py" "$A" "$E/split"
python "$S/allocation.py" "$C" "$B" "$D" "$F" "$E/grid"
python "$S/allocation_rank.py" "$E/grid" "$C/grid" "$E"
cp "$G/choices.json" "$E/"
python "$S/core_share.py" "$C" "$B" "$D" "$F" "$E/core"
for method in allocation core; do
  out=$E
  if [ "$method" = core ]; then out=$E/core; fi
  python "$S/${method}_external.py" "$C" "$B" "$D" "$F" "$out" "$LAB_CACHE" "$CACHE" "$CLS" "$REG" "$ARENA"
done
python "$S/width_draw.py" "$R" --source "$UP" --freeze "$G/width-settings.json"
python "$S/width_draw.py" "$R"
for seed in 36910 36920 36930 36940; do
  python "$S/allocation_draw.py" "$R" "$E" "$seed"
done
for pair in 36910 36930; do
  python "$S/allocation_audit.py" "$R" "$E" "$LAB_CACHE" "$CACHE" "$CLS" "$REG" "$ARENA" --pair "$pair"
done
python "$S/width_audit.py" "$R" "$E/width" "$LAB_CACHE" "$CACHE" "$CLS" "$REG" "$ARENA" --pair 36910
python "$S/width_audit.py" "$R" "$E/width" "$LAB_CACHE" "$CACHE" "$CLS" "$REG" "$ARENA" --pair 36930 --adaptive
python "$S/core_audit.py" "$R" "$A" "$E/core" "$LAB_CACHE" "$CACHE" "$CLS" "$REG" "$ARENA" --adaptive
python "$S/allocation_decision.py" "$E"
for pair in 36910 36930; do
  python "$S/allocation_storage.py" "$UP" "$R" "$E" "$E/storage-$pair" --pair "$pair"
done
```

Replay the strict refusal separately by running width_audit.py with a fresh
output path, pair 36930 and no adaptive flag. The expected error is
`insufficient accepted pool for fixed width quotas`. The adaptive path
caps each width pool at the feasible number of complete 2:1 triples and
returns any shortfall to the regular pool.

The width schedule uses addresses 88128–88367 and the ordinary bank
88368–102767. The original run generated regular tables concurrently with
scoring, using the same distributions and seeds. Replay all 240 auxiliary
observations against their source arrays. The verifier excludes volatile
worker memory and postprocessing times. An early reporting attempt omitted
operation labels for the auxiliary rows. Reconstruct them from the law
(native for graph regression, curved otherwise). The independent scalar
metadata check initially expected both tasks in a regression-only audit.
The corrected oracle directly counts regression cells on matched samples.

Review the selection, family counts and probe scores before comparing
local timings. A production scheduler, a learner and paid compute are
outside this diagnostic. The local bundle contains full ledgers, split
assignments, per-panel CSVs, the two complete leaderboards and checksums.
The repository retains compact results and hashes. Timing-dependent hashes
can differ across runs.
