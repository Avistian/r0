# Which checkout reproduces each part of the study?

To inspect the decision without any model runs, use the anonymous loss
table and the [offline exercises](teaching.md). The following steps are
for replaying locally retained evidence. They require the original
synthetic bank and receipts. Development predictions also require the
local evaluation inputs. Keep these out of the training environment.

## Training code

The [retained histories](training-trace.md) record each submission's
revision. Every continuation of a model uses the same revision as its
first segment. A seed is an initialization and a training order, so
always pair models by the seed recorded in their schedules.

| Population | Commit for both seeds |
|---|---|
| Original control | `55643782b014c26bebe6be00b9966bcdb5460da6` |
| All new graphs | `f82c36edadb566b916092193e48933121b97cb49` |
| Three matched draws and synthetic challenger | `4709674e9abde87801ae41ed57d2423f78995f1e` |
| Context-only repeat of the selected policy | `03efa5b8d96b114ea18b10220142b0e210c959dd` |

### Did the repeat change the training method?

For the first search draw and the repeat, compare the code that computes
each update before comparing scores. The following command must produce
an empty diff from the repository root.

```sh
first=4709674e9abde87801ae41ed57d2423f78995f1e
second=03efa5b8d96b114ea18b10220142b0e210c959dd
git diff --exit-code "$first" "$second" -- src/r0/modules/model/lib \
  scripts/mixture367/tabicl_batches.py scripts/mixture367/tabicl_optimization.py \
  scripts/mixture367/mixture_schedule.py scripts/mixture367/training_windows.py \
  scripts/mixture367/typed_schedule.py scripts/mixture367/blend_schedule.py \
  scripts/mixture367/mixture_validation.py
```

Also compare `tabicl_train.py` and `tabicl_specialists.py` under
`scripts/mixture367`. Their diffs are nonempty. The repeat stages the
checkpoint, metrics and inference weights to recover from interruptions.
The training loop from the first optimizer step through the stopping
condition is unchanged. The episode reader, loss functions, predictor
construction and gradient clipping also match. These checks cover source
code. Two GPU runs can differ numerically even on the same inputs.

The original control is a different comparison. Its two seeds use
different draws, the original task frequencies and the original class
order. Within the five corrected recipes the class permutation for
each training slot is fixed. Exactly 1,708 of 3,334 binary tables and
3,250 of 3,333 multiclass tables receive a nonidentity permutation.
Each table has four training views. To reproduce the counts, read a
seed's `tables` list in the compact schedule and compare each
`class_order` with its sorted version. The original control has no
such field. A gain over that control can reflect any of these changes.

### Other revision differences

After the primary runs, code review added [interruption recovery](checkpoint-recovery.md),
moved clients to public module entry points, shared the class-preserving
support selection between the learner and tree screen, and isolated the
upstream CPU random generators. Keep those changes distinct from the
implementations that produced these scores.

## Replaying a bank with its original checksums

The synthetic selection checks bind exact source files as well as table
bytes. One consequence is that even a changed import path in a generator
makes the historical evidence fail verification with the current source.
Keep the historical code in a separate checkout. Do not edit checksums
on existing receipts. The following detached checkout includes the
[context replay](context-replication-plan.md) and matches the generator
and bank receipts used in this experiment.

```sh
rev=393ccba1d827f560f35f2d4715e5f8a96fb593c7
old=$(mktemp -d)
git worktree add --detach "$old" "$rev"
test "$(git -C "$old" rev-parse HEAD)" = "$rev"
DOC=docs/verification/issue367/tabicl
frozen="$old/$DOC"
imports="$old/scripts/mixture366:$frozen:$old/src:$old/scripts:$old/scripts/mixture367"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

Use paths from [the synthetic inputs](matched-inputs.md) for `OUT`,
`S1` and the [search input](matched-search.md) `SOURCE366`, pointing
to the identity experiment, the four S1
sources and the historical coverage bank respectively. The authorized
reader needs the [original decision](recipe-catalog/sealed.json) and
its preserved local files. The added replay writes to new directories.

Start each arm with an empty directory when using this revision.
The historical driver trusted the measurements in a partially written
file. Every completed run of the first pass started with table one.
The current [driver](context_draw.py) recomputes all cached probe results
and selection keys before it can sign off a resumed arm. It compares
the expected digest with the complete file before writing the receipt.
The new source has a different program digest. Keep that evidence separate.

```sh
seal=85e8a6d27ebeb638f5df27b9c85ebafa9f2060d627891fecc5d037d17f458611
echo "$seal  $OUT/frozen/sealed.json" | sha256sum --check
measured="$OUT/replay-measurements"
grid="$OUT/replay-grid"
test ! -e "$measured" && test ! -e "$grid" || exit 1
for arm in native history nine-wide equal-weight fresh supplement rare wide
do
  PYTHONPATH="$imports" python -BPu "$frozen/context_draw.py" \
    --root "$OUT" --pool "$S1" --arm "$arm" --seal "$seal" --out "$measured"
done
PYTHONPATH="$imports" python -BPu "$frozen/context_grid.py" \
  --root "$OUT" --pool "$S1" --bank "$SOURCE366" --measured "$measured" \
  --seal "$seal" --out "$grid"
```

For a second, fresh pass, use another empty measurement directory.
Compare each `rows.jsonl`, `receipt.json` and every file under
`ready/` byte for byte. To check a mask directory digest, run
`(export LC_ALL=C; sha256sum *.npz) | sha256sum` inside a nonempty directory.
An empty directory contributes the SHA-256 digest of
an empty byte string. The second pass tests repeatability of these
measurements. It supplies no additional training observations.

The same historical environment can read the original [192 independent
synthetic graphs](graph-holdout.md) with `score_graphs.py`. Use the
interpreter's `-P` option to prevent the calling directory from taking
precedence over the selected module path. Read a repeat with the current
code only after verifying its new, separate receipt.

## Check the changes without spending GPU credit

With the pinned upstream prior, repeat slots 0 through 47 using one
proposal per slot and the same environment variables as the
[graph trial](graph-training.md). Compare each JSON line after the
program header and compare all accepted files by byte. The check of
random-state isolation reproduced **48 proposal records and 19 accepted
files**. Both parameter and gradient comparisons to the pinned reference
also reproduced their reports byte for byte, including the deliberately
perturbed weights. The generator test covers one complete task, width and
categorical fraction block. The archive checks still need the exact code
that generated the original files.

## Check the policy and the second publication

Start with the unmodified study and anonymous errors from
[the original evaluation](reproduce-outcome.md). Take the trusted
study digest from the published results. The [publication script](context_population.py)
runs the independent ranking on those errors, checks the selected
condition and re-creates the physical draw. It needs the current
driver and the historical imports above. No GPU is involved.

```sh
# For the historical replay, start with empty measurement directories.
test -n "$STUDY"
echo "$STUDY  $OUT/matched-scores.json" | sha256sum --check
name=$(python -I -c 'import json,sys
print(json.load(open(sys.argv[1]))["decision"]["carry_forward"])' "$OUT/matched-scores.json")
digest=$(sha256sum "$grid/context-replay.json" | cut -d ' ' -f1)
PYTHONPATH="$imports" python -BPu "$DOC/context_population.py" \
  --root "$OUT" --pool "$S1" --bank "$SOURCE366" --measured "$measured" \
  --grid "$grid" --digest "$digest" --seal "$seal" --primary "$STUDY" \
  --name "$name" --workers 3 --out "$OUT/repeat"
```

The original grid policy must still pass admission on the second
draw. Check the publication's count of distinct files, its 40,000
training views and the unchanged validation manifests. Follow
[the archive check](matched-publication.md) with the selected directory
under `$OUT/repeat` and the name suffixed by `-repeat`. Check the
generated archive digest, byte count and index against the repeat pin.
Compare `repeat-decision.json` with the one in the training revision.
It binds the selected condition, two physical indices, two selection
receipts, context replay, original study and anonymous error digest.
Only these small receipts are needed by the training launcher.

Use the current verification code with the separately registered
repeat. The next command writes both window receipts to the publication
directory and to the study root for the trajectory reader. Use fresh
output paths.

```sh
key=$(sha256sum "$OUT/repeat/selection.json" | cut -d ' ' -f1)
PYTHONPATH="$PWD/scripts/mixture366:$DOC:$PWD/scripts:$PWD/scripts/mixture367:$PWD/src" \
  python -BPu "$DOC/matched_exposure.py" --root "$OUT" --seal "$seal" \
  --name "$name" --repeat "$OUT/repeat" --digest "$key"
```

Recompute both [dry-run plans](matched-publication.md) with
`v2-$name-repeat-a` and `v2-$name-repeat-b`. Compare the schedule
digests and optimizer counts with those receipts before considering
any training. The private development inputs stay on the evaluation
machine. The offline repeat exercise in the instructor pack checks
the grid and both pairs of errors independently.
