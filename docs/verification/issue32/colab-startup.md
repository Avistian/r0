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
