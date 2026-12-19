# Verify a restart when the worker saved only step zero

An interrupted training process can leave a complete initial checkpoint,
even after one or more updates were computed. No update survives until
the next checkpoint. Retain the interruption and its entire reservation.
Inspect both the retained state and the subsequent run before counting
the latter as a repeat of the same experiment.

## Reproduce the discrepancy

The first graph-only attempt with seed 36702 left only the initial
checkpoint. Its audit, schedule, manifest, first metrics and reservation
were intact. The verifier could load the checkpoint, recompute its SHA-256
fingerprint from the state dict, and match the original evaluation on both
panels. Regenerating the same seeded network locally still yielded a
different fingerprint. A new copy of the same audit produced exactly the
same first metrics on the next attempt.

Compare tensors before considering any tolerance. Of 904 tensors,
896 were identical across the two computers. The eight exceptions
were four learned classification tokens and the inducing vectors in
three column layers, for each of the two task models. The maximum absolute
difference in any FP32 weight was 3.353 × 10⁻⁸. All eight come from
the same normal initializer, with standard deviation 0.02. Both runs
initialize the model on the CPU and move it to the accelerator afterward.

## An independent check of the starting weights

Use the original AArch64 verification host, PyTorch 2.15.0+cpu,
and GCC 13.3.0. Use the same environment variables as for the other
offline verification scripts. The [reproduction](replay_initial.py)
requires only source code and installed headers. It reads no run files.

```sh
DOC=docs/verification/issue367/tabicl
PYTHONPATH="$PWD/scripts/mixture366:$DOC:$PWD/scripts:$PWD/src" \
  OMP_NUM_THREADS=1 python -B -P "$DOC/replay_initial.py"
```

1. Build the unchanged model once per seed with its normal CPU initializer.
2. Build it again, consuming the same uniform random stream for each
   `torch.randn` call. Every buffer has a multiple of 16 entries.
3. Apply the vectorized FP32 Box–Muller transform in groups of 16.
   Use [a local compatibility layer](replay_initial.cpp) for the installed
   PyTorch AVX2 logarithm and sine/cosine implementations. The compiler
   flags and rounding order matter. Rounding the subtrahend in the cosine
   polynomial before a fused multiply-subtract reproduces the worker's
   results. The header must have the expected digest.
4. Calculate the hash over ordered names, shapes and every FP32 byte.
   Compare both outputs against the pairs in [the verifier](scale_learning.py).

| Seed | Native AArch64 | Reproduced vectorized transform |
|---|---|---|
| 36701 | `7b5fe70c6ed5a862102cec730b24b1081c874fb08f3e5e5053716f7286dd28a9` | `df93b371c2635bb38340f12002f1a508abbad79cc68f66a81a46f294f7964452` |
| 36702 | `b4b592393c562e9637f4f810c45be882bece8f1fbcf5f07b0260d72d1cbc9f30` | `55b0fdb1ec07ce529f2c64be59bf837c711eee8d868786c79c5c744cc4852a94` |

The second 36702 result matches every stored tensor and the complete
worker fingerprint. The 36701 vectorized value is a prediction from
the same transform. That worker retained a later checkpoint, so this
experiment has no independent step-zero file for 36701. The arithmetic
reproduction establishes a matching numerical path. It does not identify
the provider's exact CPU or compiler.

## What the verifier accepts

A different fingerprint is acceptable only for the corresponding exact
seed and ordered pair above. A changed hash, wrong seed, modified optimizer,
stage extension or inconsistent history fails verification. In the case
of a complete restart, the new first event must equal the interrupted
one. The verifier counts the zero-progress reservation but credits it
with zero updates. The pinned initialization check never changes model
weights, training code or evaluation inputs.

## What happens at later checkpoints

When an interrupted worker has already restored a positive step but has
saved no further updates, require the same step, full event history, model
fingerprint and byte digests of every restored file. Verify the new
call, audit and reservation separately. Count the new charge, keep the
last durable step and require an advancing segment before scoring.

For the matched runs, reserve time to export both predictors at 5,000
and 10,000 updates. Before the final interval, when timing samples are
available, allow the slower of the two latest intervals plus 20 seconds.
This margin is an operating choice. It cannot guarantee completion.
If there is too little time, return the earlier checkpoint and continue
from there. The 1,800-second worker alarm, 2,100-second container limit
and the requirement for a complete export at each boundary remain in force.
