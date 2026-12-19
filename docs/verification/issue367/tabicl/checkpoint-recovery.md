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

Keep the same training revision for every segment. The last update
of a paid segment stays in a staging directory until the worker has
exported the predictors and measured the segment. It commits both
the measurement and the checkpoint through the same file replacement.
If export fails at 5,000, the provider can still collect the checkpoint
at 4,500. A retry from that checkpoint repeats the final 500 updates.
It cannot skip those updates or claim the incomplete boundary. Similarly,
a snapshot that predates its checkpoint commit stays out of the manifest.

An interruption before the next checkpoint can also return the original
parent unchanged. Accept that case only after checking the child call,
history, files, parent revision and weight fingerprint. Continue from
the new evidence directory and keep the original step. An
[interruption at step zero](initial-restart.md) has a separate
verification path.

The provider retains a separate directory for each charged attempt.
A prior reservation remains in the cumulative total even if training
was interrupted. Checkpoint recovery neither authorizes a submission
nor releases a previous reservation.

The transformer launcher checks the approved revision, extracts its
committed source and verifies the upload before adding a reservation
to the ledger. A changed revision or failed local archive
therefore leaves the ledger alone. While holding the ledger lock it checks for
an existing continuation of the same parent. A lost client connection
can leave a live call. Recover that call by its identifier. A second
output directory alone cannot authorize a duplicate. An earlier
provider refusal at spawn can be reconciled with the original app
and submission files and a matching refusal log. The ledger continues
to count its full reservation.

### Can the launcher reuse an existing archive?

By default the launcher makes a separate private copy. If another
12 GB copy would exhaust local storage, `--link-readonly-archive`
allows an operator to use a private hard link to an existing verified
synthetic ZIP. The operator must own the archive, set its mode to
`0400` and keep exactly one link before submission. The temporary
directory and the archive must share a Linux filesystem with read
leases. Leave the input unchanged until the launcher finishes mounting it.
Use this option only when you control the archive directory. A read
lease protects file contents. Another process can still rename or
remove the directory entry between a link-count check and cleanup.
Use the default copy in a shared directory where this can happen.

The launcher binds the private path to the original file, acquires a
kernel read lease and rechecks the full SHA-256 before reserving. It
checks the lease again after upload and before starting the GPU. An
existing open writer prevents reservation. A lease break during upload
prevents the call and leaves the reservation charged. A path replacement
cannot redirect the private link. The launcher removes the private link
immediately after the mount check and before requesting a worker.
The default copy survives until the call identifier is recorded.
Every continuation must meet the
same checks. The worker verifies the bundle digest before using it.

The [lease tests](../../../../tests/workflows/test_tabicl_linked_upload.py)
use real files and conflicting opens. The [provider test](../../../../tests/workflows/test_probe_provider_367.py)
also breaks a lease after reservation and checks the simulated call count.

The same rule applies to a refused first call and to a refused
continuation. Preserve the refusal directory as a sibling named
`no-call-<identifier>` beside the intended run. Keep the original
`app.json`, `submission.json` and `submit.log` together. The log must
identify the same app, show the call to spawn and the specific
provider conflict for a stopped or disabled app. A call receipt or
a log showing the client waiting for a result prevents this exception.
A lost connection alone gives no evidence that the worker never started.

For a local lease failure before spawn, keep `lease-refused.json`
and the matching `stage=upload lease_refused` line in `submit.log`
with that same evidence. The verifier matches the application, source
revision, archive, audit and reservation. A call receipt blocks a retry.
An external replacement can leave the temporary link as the last copy.
When the launcher detects that condition, it preserves the file next
to the input with a `-recovered.zip` suffix. After an abrupt process
death, check for a live call and confirm the second link belongs to
abandoned scratch before cleanup.
The launcher refuses extra links.

After a genuine step-zero checkpoint, verify the initial state before
starting from the same pool, seed and revision with a new reservation
under `continuation/`. A positive checkpoint uses `--continue-from`.
The [trajectory reader](scale_learning.py) records refused attempts
separately, counts all charges and checks that every reservation with
the same audit digest is accounted for once the run makes progress.

The context-only repeat is one pair. The first reservation checks for
room for ten attempts, twice the largest observed count for one seed
of the comparable mixed draws. Only the current attempt gets added.
Each later attempt must also fit under the cumulative limit. This
allowance cannot guarantee that both seeds finish if the provider
interrupts a large number of attempts.

## Verify locally

The [interruption tests](../../../../tests/workflows/test_tabicl_training_attempt.py)
raise errors during serialization and installation, including an error
during the retry. They compare full recovered states with their log
files and check the previous attempt. The [training tests](../../../../tests/model/test_tabicl_training.py)
also compare the resumed weights and histories against uninterrupted
training. The [segment tests](../../../../tests/workflows/test_reference_resume.py)
check the preflight decisions with local fixtures. The
[export tests](../../../../tests/workflows/test_tabicl_export_recovery.py)
interrupt both the export and the installation of a complete boundary.

These improvements follow the measured runs. Their checkpoint files
and logged outcomes have been kept intact. The new safeguards were
tested locally. No new paid run was needed for these checks.
