# Replenish the selected synthetic mixture

The [inventory calculation](scale-stock.md) left at least 2,448 places
to fill. The [longer context experiment](context-training-results.md)
used only familiar tasks. To study new problems, prepare a replacement
bank outside the 10,000 physical sources in the corrected draw. A second
presentation of the same original graph counts as reuse, regardless of
the labels, masking or encoding.

This note describes candidate preparation. It records the initial
small checks and the expansion rule before evaluating any model on
a replacement bank. The first generation jobs had already started.
Generating a table, passing the filters, being selected and entering
a training batch are four different events.

## Keep the question fixed

Keep the selected policy `g35-native-b1-h0-m6`. The original 51 cells
lock the mix of graph, Native, History, Nine-wide and Equal-weight
sources, task types, class counts and two strata of graph binary
imbalance. Retain the old assignment of a shared graph to a source.
Keep the same 6% mask rule for eligible sources and the same priority
function. Inputs to the selection key and difficulty probes come from
the labeled context. Use the complete source and payload hashes for
identity, integrity and overlap checks only.

Recheck the [original quality and coverage rules](matched_coverage.py).
Report how many tasks pass both labeled learnability probes by task and
family, along with missing values, categorical predictors, rare classes
and feature widths. Holding counts fixed cannot guarantee equal
difficulty. In particular, even an admissible second bank could have a
large drop from 3,305 useful regression examples out of 3,333.

## Generate only the missing kinds of examples

### Binary classification

The [binary driver](scale_binary.py) uses the existing
[request generator](../../../../scripts/mixture367/coverage_policy.py).
All 3,008 requests are for two classes. Before adding the base offset
of 20,000, use every third index from 51,840 through 56,829 that calls
for an ordinary binary task. Take the imbalanced binary requests from
every third index from 38,400 through 51,453. The imbalanced group
requires 32 to 612 minority labels out of 3,072. For ordinary examples
require more than 612. Preserve the four width bands and the cells with
and without a request for missing values.

| Binary requests | Per width and missingness cell | Eight cells |
|---|---:|---:|
| Ordinary | 104 | 832 |
| Imbalanced | 272 | 2,176 |

Draws vary the number of categorical features as well as their level
counts. There is no requirement that every example be categorical.
Keep the first qualifying proposal per position. Retain the cause of
each refusal and the full request, up to 128 attempts. Check all four
support partitions and the original quality filters. An exhausted
position contributes no candidate. Partition the ordered request list
by stride across three workers. The preliminary eight positions are
disjoint from this list and cannot enter the bank.

### Regression

From the five original S1 schedules, exclude every scheduled source and
the entire later reserved blocks. Consider only surplus regressions
from training blocks 86–93. This leaves 761 Native and 10 History
examples. Two full replays agreed on all 771 column maps. Measuring
those candidates retained 579 Native and 9 History examples. The
filters removed 158 repeated, 23 affine-recoded and 2 target-copy
examples. Keep all these decisions in the ledger.

Use additional disjoint blocks from the original generation plans.
Run the whole proposal and selection procedure for a block, including
the other tasks needed for its ranking. Only selected regressions
can enter the replacement inventory. Respect the following order
within each source even if the jobs finish out of order.

| Family | Available new block IDs in order | Useful in first draw | Useful in old leftovers |
|---|---|---:|---:|
| History | 110, 112, 114, 116 | 902 | 344 |
| Nine-wide | 111, 113, 115 | 916 | 520 |
| Native | 117, 118 | 917 | 276 |

The leftover counts precede the surplus recovery. Start with blocks
110, 111, 112 and 117. For each family, apply the same mask and
selection priorities as in the original draw. Include further whole
blocks in the order shown until that family's regression quota is full,
the number passing both probes reaches at least 95% of the original
useful count in the family, and no selected regression has just two
response levels, or until this list is exhausted. This 95% target guides
the amount to generate. The original population rules determine
eligibility. Describe remaining differences and keep failures visible.
Do not use model scores or outcomes on the development panel to choose
a block. Unused candidates remain outside training.

### Trace the origin of each column

The [regression audit](scale_regression.py) verifies the signed
schedules and the original block assignments. For new blocks it rebuilds
the proposed requests, routes the responses using the recorded signals,
repeats the ranking and checks the shape quotas. It independently
recomputes the ordinary Nine-wide routing signal for each selected
regression. It does not recompute the signal for every unselected
proposal.

Regenerate the original graph and recover the categorical origins from
the generator. At a width reduction, repeat the generator's chosen
indices. Identical columns can have different origins, so a value match
cannot identify a column. Reject ambiguous same-width permutations in
ordinary History masking or quantization at widths of four or fewer.
Apply the original target transform again. Re-encode the episode with
its recorded format version and require a byte match, including the
query partition. A mismatch stops the audit. Never use a matching
query value to choose one of several column origins.

The [measurement driver](scale_measure.py) checks identities, file
digests, response support, labels and window eligibility. It records
the base features, the quality probes, legal alternate masks and all
rejection reasons. The proof includes code digests. A partial replay
or pilot report cannot authorize the full regression inventory.

## Offline reproduction

Use the repository verification environment for measurement and the
isolated [upstream environment](archive-pins.md) for regeneration.
Use local copies of the approved source archive, split library and S1
inputs. Set `VP` to the isolated Python executable, `SRC` to the
upstream source directory, `S1` to the five-arm directory and
`LIBRARY` to the frozen split library. Choose a large local scratch
directory as `WORK`. The code below starts no remote job.

```bash
set -eu
DOC=docs/verification/issue367/tabicl
export PYTHONPATH="$PWD/$DOC:$PWD/scripts/mixture366:$PWD/scripts:$PWD/scripts/mixture367:$PWD/src"
export PYTHONHASHSEED=0 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for part in 0 1
do
  "$VP" -s -BPu "$DOC/scale_binary.py" --upstream "$SRC" --pilot \
    --part "$part" --parts 2 --out "$WORK/pilot-$part"
done
python -BP "$DOC/check_scale_inputs.py" binary --pilot "$WORK"/pilot-{0,1}
"$VP" -s -BPu "$DOC/check_scale_inputs.py" regression \
  --pool "$S1" --library "$LIBRARY" --upstream "$SRC"
```

The [checks](check_scale_inputs.py) introduce tied columns, changed
responses, a ranking swap, a false minority count and altered ledgers.
They also verify the new block addresses and replay each operation
present among the selected regressions in the first signed block.

For a full binary part set `part` to 0, 1 or 2. Compare the digest
below to the generation receipt before using it.

```bash
folder="$WORK/binary-$part"
"$VP" -s -BPu "$DOC/scale_binary.py" --upstream "$SRC" \
  --part "$part" --parts 3 --out "$folder"
key=$(sha256sum "$folder/selection.jsonl" | cut -d' ' -f1)
python -BPu "$DOC/scale_measure.py" --kind binary --input "$folder" \
  --sha256 "$key" --out "$WORK/binary-$part.jsonl"
```

For example, to prepare Nine-wide block 111 use the original recipe.
Keep the upstream random seed, raw precision and schedule fixed.

```bash
folder="$WORK/block-111"
"$VP" -s -BPu -c 'from official_reference import no_network
import sys
sys.addaudithook(no_network)
from prepare_pool import main
sys.exit(main())' --arm nine-wide --block 111 --storage-bytes 2000000000 \
  --out "$folder" --upstream "$SRC" --library "$LIBRARY"
seal=$(sha256sum "$folder/receipt.json" | cut -d' ' -f1)
proof="$WORK/origins-111.jsonl"
common=(--pool "$S1" --library "$LIBRARY" --block "$folder")
"$VP" -s -BPu "$DOC/scale_regression.py" --upstream "$SRC" \
  --arm nine-wide --receipt "$seal" "${common[@]}" --out "$proof"
key=$(sha256sum "$proof" | cut -d' ' -f1)
python -BPu "$DOC/scale_measure.py" --kind regression --input "$proof" \
  --sha256 "$key" "${common[@]}" --out "$WORK/regression-111.jsonl"
```

Use a 4,500,000,000-byte storage allowance for History and
2,000,000,000 for Native and Nine-wide. For S1 surplus use
`--arm surplus` and omit both `--block` and `--receipt` in the
audit. Omit `--block` in measurement as well. A valid run needs a
complete proof, including the final code digests. Keep raw proposals,
per-table logs, full hashes and local execution details outside Git.
