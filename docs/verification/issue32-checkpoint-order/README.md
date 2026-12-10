# Checkpoint order survives wall-clock changes

The full-suite failure retained in [the Drive repair evidence](../issue32-drive/README.md)
showed interrupted recovery keeping steps 20 and 50 instead of 25 and 50. Its
trace timestamps moved backward between saves. Both rotation and directory-based
resume used mutable filesystem modification times.

## Reproduction

Run in the configured verification environment:

```sh
python3 scripts/run_check.py pytest tests/training/test_checkpoint_order.py
```

The first test creates real checkpoints through `Trainer`, changes the oldest
checkpoint's mtime to a future value, then saves two more updates. Before the fix,
rotation deletes the valid preceding checkpoint. After the fix, the latest two
saves remain; changing the preceding checkpoint's mtime cannot change resume
selection. Corrupting the latest tensor archive still produces an explicit
fallback to the preceding complete save.

## Ordering rule

New saves carry an increasing `checkpoint_sequence` in their hashed state. The
next value is one greater than the highest sequence among valid retained saves.
Rotation and directory-based resume share the same validated ordering. A save
following intentional rollback is newer even when its training step is lower;
repeated saves at the same step are also ordered. Published checkpoints remain
protected from rotation. Incomplete or corrupted saves are excluded and reported
on directory-based resume. Sequence values order valid retained checkpoints;
they are not an execution budget or a globally unique event identifier.

Legacy checkpoints without the sequence sort before sequenced saves, by committed
step and then directory name. Their historical save chronology cannot be recovered
from unreliable timestamps, especially across rollback or repeated same-step
saves. An explicit checkpoint path remains available to select a legacy save.
The regression suite reconstructs legacy state and checks resume and rotation.
Source/environment matching remains enforced; the format fallback does not waive
source identity or permit an old-source checkpoint to resume under changed code.

These are local CPU/filesystem checks. They do not establish hosted Drive behavior
of this revision and do not rerun or replace the frozen v2 learning acceptance.
