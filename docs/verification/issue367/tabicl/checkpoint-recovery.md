# Recover an interrupted experiment

A saved update consists of the weights, optimizer state, plan, step and
the accumulated metric history. The JSON lines are the readable copy of
that history. A checkpoint and its visible log must describe the same
update before they can be used as evidence.

## What happens if a worker stops during a write?

The [checkpoint writer](../../../../scripts/mixture367/training_attempt.py)
keeps two slots in a sibling directory. For an output named `run` this
is `.run.training`. Each write uses the slot outside the current record.

1. Serialize the state and, for the TabICLv2 run, its complete metrics
   to temporary files. Check that the last measurement has the same step
   as the state. Compute a digest for each finished file.
2. Place the new files in the inactive slot. The previous checkpoint is
   still usable. Replace `current.json` in one rename. That operation
   selects the new generation.
3. Link the selected files into the ordinary run directory, then record
   the generation ID in `installed.json`. The two ordinary names can
   briefly disagree. After an interruption, a local resume or worker
   recovery checks the committed hashes and completes the installation.
   It can itself be interrupted and retried.
4. Save the two inference networks in temporary storage and reload them
   together to check weights and configuration. Only finished files can
   reach the export paths. Publish the final measurement last.

These are process-interruption checks on a filesystem that supports hard
links and atomic renames within a volume. The code assumes one writer.
It does not promise recovery after loss of the filesystem. Preserve the
hidden sibling alongside the active directory for local recovery. Do
not edit the visible checkpoint or training log in place. The visible
files share storage with their committed generation.

## Local attempts

After verifying the saved plan and state, a local resume creates a new
attempt record. The working path stays stable. The previous attempt's
directory contains an `evidence` copy of its outputs as they were
before resumed training. Each new record includes the logical run,
attempt ID, parent attempt, starting step and parent checkpoint hash.
A pre-existing run without an attempt record gets an imported parent.
The operator needs disk space for the prior checkpoint and the archived
attempts. These local experiment scripts run independently of W&B.

## Paid segments

Keep the same training revision for every segment. A continuation
must advance the saved step within its reserved interval. Reaching the
boundary requires a measured export. For example, an interruption at
4,500 of 5,000 can still leave a resumable checkpoint. An interruption
at 5,000 with no measured export cannot start the next segment. Check
the parent evidence and restore a verified earlier state before making
a new spending decision. The tool rejects an incomplete boundary before
another reservation. An [interruption at step zero](initial-restart.md)
has a separate verification path.

The provider retains a separate directory for each charged attempt.
A prior reservation remains in the cumulative total even if training
was interrupted. Checkpoint recovery neither authorizes a submission
nor releases a previous reservation.

## Verify locally

The [interruption tests](../../../../tests/workflows/test_tabicl_training_attempt.py)
raise errors during serialization and installation, including an error
during the retry. They compare full recovered states with their log
files and check the previous attempt. The [training tests](../../../../tests/model/test_tabicl_training.py)
also compare the resumed weights and histories against uninterrupted
training. The [segment tests](../../../../tests/workflows/test_reference_resume.py)
check the preflight decisions with local fixtures.

These improvements follow the measured runs. Their checkpoint files
and logged outcomes have been kept intact. The new safeguards were
tested locally. No new paid run was needed for these checks.
