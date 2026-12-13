# CPU recovery on eight consecutive prepared pairs

**PASS for offline packing and source recovery. Production HOLD.**
All 16,128 selected tasks from [blocks 70–85](https://github.com/Avistian/r0/pull/395)
packed on CPU in proposal order. Eight controlled restarts preserved every
acknowledgement. No model or optimizer ran.

[Pair receipts](pairs.csv) · [Reproduce the check](run.md)

## What was measured

- The original Revised split recipe selected 1,008 tasks from each
  1,200-proposal inventory. Each pair contained 2,016 unique tasks.
  A separate pass verified all 16,128 payload sizes and SHA-256 digests.
- The public prepared reader used batches of eight with four prefetched
  batches. One reader acknowledged 1,000 tasks and fetched another eight.
  Two readers restored the source checkpoint at 1,000. They replayed the
  pending batch and acknowledged the remaining 1,016 tasks. The fetched
  sequence overlaps at recovery. The consumed sequence has no duplicates.
- Every input had 614 context rows and 410 queries. There were 6,612,480
  query targets in the packed inputs. Widths ranged from 2 to 119.
  The CPU packer verified finite numeric inputs. This is a count of
  available targets, without training or learner-quality measurements.
- Ready files including manifests occupied 583,811,476 to 593,537,683
  bytes per pair. The smallest margin under 600 MiB was 35,607,917
  bytes. All eight retained together occupy 4,716,085,116 bytes.
  The cap applies to each published pair. It excludes upstream arrays,
  logs and filesystem allocation overhead.
- Ranking and publication with three workers took 123.77 to 159.74
  seconds per pair on a shared host. These times exclude source
  generation and consumption. No concurrent publication during
  training, rolling eviction, accelerator wait or cost was measured.

## Evidence boundary

The archive `r0-366-packing-910f0e02.zip` contains manifests, publication
receipts, packing summaries and both event streams per pair. Its
SHA-256 is `910f0e02a99bba6c6f1c974197bdd9e5e9d7901084c476ec2912434840ae1dd5`.
The original [confirmation archive](https://github.com/Avistian/r0/blob/71e047bbf4172772c4282a392a77a497e7245a02/docs/verification/issue366/confirmation/README.md)
contains the selection decisions. Recounting from both extracted archives
reproduced the CSV byte for byte. Mutating a consumed key, restore cursor,
delivered identity or exposure separately stopped the recount.

The historical block 64 refusal still stands. The result gives eight
independent reader restarts on consecutive pairs. It cannot establish
uninterrupted supply across pairs or full training-checkpoint recovery.
Those production measurements remain with [#352](https://github.com/Avistian/r0/issues/352).
