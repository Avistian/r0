# Prepare two revised split blocks for delivery

Use the [public profile](README.md) with the verified synthetic library
and retained upstream arrays. Each block needs all 1,200 pairs of
`native/<address>.npz` and `native/<address>.json` files from the
pinned source. Use trusted local inputs. The reader checks the request
metadata and array digest. The sidecar alone cannot establish provenance.

Set `RAW`, `LIB`, `S` and `O` as in the profile instructions. Choose
a new output directory for each attempt.

```bash
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python "$S/prepare_public.py" "$RAW" "$LIB" "$O/public-pair" --first 48 --workers 2
```

The adapter asks `TrainingMixture` to rank both blocks from scratch.
It filters the original proposal sequence to the selected addresses
and concatenates the two sequences. Iterating `inventory.delivered`
directly would change that order. No previous delivery CSV is used.
Each serialized episode round-trips through the full reader and passes
the compact reader's identity and 614 context / 410 query checks.
A directory rename publishes `ready/` only after both blocks succeed.
Only the episodes and schedule count towards the 600 MiB payload limit.
Budget separately for raw inputs, library, memory and receipts.

## Check the frozen schedule and first fresh refusal

The conformance command uses the retained block 64 native files from
the [fresh run](source64.json). It verifies the frozen schedule digest
from [the earlier preparation](https://github.com/Avistian/r0/blob/c98a95f2459115f0b62317866259ae79c091905c/docs/verification/issue366/search/strata/paired-results/prepared/receipts.csv)
and rehashes each episode against that schedule. It then tests the
quota refusal on block 64 before any request for block 65.

```bash
python "$S/check_prepare_public.py" "$RAW" "$O/public-fresh-raw" "$LIB" "$O/adapter-check"
```

For a reader, use the directory `pair/ready` inside the check output
and compare the schedule and recipe digests to the independent pins
below. Treat the adjacent `published.json` as a local receipt.

| Input | SHA-256 |
| --- | --- |
| Schedule for 48 and 49 | `9e4853b99be20a693e27deea2315871ad0c06bbb3dbe40a8ce56bba8b447e7ae` |
| Recipe | `e1feb6564b924bcb94a39b8fa75eb656c872f22059505921deffab4a2fcb8d3f` |

## Observed local results

The adapter reconstructed 2,016 episodes from the 2,400 proposals in
blocks 48 and 49. All payload hashes and sizes matched. The schedule
matched byte for byte. The ready directory totaled 593,420,132 bytes.
Preparation took 362.57 seconds with two ranking workers, sequential
episode verification and shared CPU load. This includes loading and
ranking. It excludes upstream generation and trainer consumption.

Block 64 [missed its native regression quota](refusal64.json) by one.
The adapter raised the quota error and left the attempt directory
empty. No partial schedule, replacement draw or automatic retry was
used. The successful reconstruction demonstrates compatibility on the
frozen pair. Fresh supply reliability remains unresolved.
