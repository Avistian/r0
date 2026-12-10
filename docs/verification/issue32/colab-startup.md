# User-reported Colab startup failure

The user selected ordinary training, CUDA, and online W&B in Python 3.13 Colab.
The worker exited before training and tracking initialization:

```text
ValueError: CUDA requested but unavailable; no silent CPU fallback
```

The original notebook displayed only `worker failed; inspect retained worker log`.
The user supplied the retained traceback; it identifies `prepare_device` rejecting
unavailable CUDA. This establishes a reported failed startup, not GPU training,
learning acceptance, online W&B service availability or Drive recovery.

The public CLI regression hides CUDA devices and reproduces the generic report.
The fix retains the specific exception in the structured FAIL report and preserves
the traceback. The notebook checks CUDA availability before launching a worker;
CPU remains an explicit ordinary-experiment choice. No automatic retry occurs.
Both independent reviewers found no substantive issues in this narrow correction.

The original published head `dd92311212b08c6652a2b4b1fad8180e141471c0` passed
[all hosted CI jobs](https://github.com/Avistian/r0/actions/runs/48534031509).
This does not erase the later user-reported startup failure.

## User-reported GPU run and host-memory stop

A subsequent user-started ordinary CUDA run reported 256 updates, 768 tasks,
3,072 examples, and a final step-256 checkpoint. It retained `INCOMPLETE` because
process-tree host memory reached 2,150,879,232 bytes against a 2,147,483,648-byte
limit. The supervisor returned -9 after 42.88 seconds. Reported GPU peak allocation
was 35,309,056 bytes; GPU allocation is separate from the host-memory cap.
These are user-supplied measurements, not independently replayed hosted evidence.
Learning acceptance remained NOT_RUN; checkpoint restoration and online W&B
availability were not established by this report.

The notebook had carried the local 2-GiB configuration into an ordinary Colab run.
It now exposes `COLAB_HOST_MEMORY_GIB = 8` for new ordinary Colab configurations,
while retaining the controlled example's 256-update/five-minute limits. The failed
run and its budget remain unchanged; changed limits require a new run directory.
The ordinary control cannot alter either frozen verification profile.

The actual configuration cell reproduced the old 2-GiB default (retained RED),
then confirmed 8 GiB for Colab, 2 GiB locally, and unchanged frozen profiles even
when the ordinary control is set to 64 GiB (retained GREEN). Both reviewers found
no substantive issues in this narrow notebook correction. No agent launched a
hosted run or automatically retried the failed user run.

## Reusing an older Colab source clone

An existing Colab clone lacked the notebook's newer pinned revision. Checkout
returned 128. A local isolated clone at the earlier published revision reproduced
`fatal: reference is not a tree`; fetching the exact pin followed by detached
checkout succeeded and HEAD matched the pin. The user also reported successful
manual fetching in Colab (exit 0).

Setup now fetches `origin REVISION` before detached checkout on every invocation.
It retains immutable source identity, does not force checkout over local edits,
and stops if fetching fails. Both narrow independent reviews found no issues.
No package install or cloud training was performed by the local Git reproducer.
