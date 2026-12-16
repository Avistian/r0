# #367 Step 0f · CPU verification and A100 operator probe

GPU throughput, memory, SDPA dispatch, compilation overhead, learner
wait and MFU are **NOT MEASURED**. No spend or launch is authorized
by this document. Piotr owns the hardware run.

## Compute-only probe

On an approved A100 host with an existing checkout and dependencies,
choose a new output file. The script refuses other devices.

```bash
PYTHONPATH=src python scripts/bench_a100_mfu.py --out probe.jsonl --scale small
```

The [probe](../../../scripts/bench_a100_mfu.py) keeps synthetic BF16
inputs and context labels on device. It runs the learner's batched
regression tensor path, scalar FP32 loss and backward. There is no
generator, host input loop or optimizer step in the timing. Three warmup
steps precede ten measured steps, synchronized at timing boundaries.
Each JSON line records one batch size (4, 8, 16, 32) at 4,096 or 1,024
rows and 256 features. Context uses 75% of rows. An OOM stays visible.
Other failures stop the probe. Peak allocated GiB includes warmup.

The [FLOP estimate](../../../src/r0/modules/model/lib/compute.py)
counts each matrix multiply-add twice, including attention products.
It excludes elementwise work, normalization, softmax and recomputation.
A CPU test compares it with PyTorch's operation counter using explicit
math attention. Achieved TFLOPS is three times the forward FLOPs per
table times tables per second divided by 10¹². MFU divides this by
312. This convention measures model work. It does not account for
optimizer work or data preparation.

Repeat with `--checkpoint` or `--eager` into separate files to
measure recomputation or dynamic compilation effects. Compare like
shapes, scale and batch size. A full training probe is still required
to qualify VRAM, wait fraction, actual rate and costs.

## Training controls

- The online stream spawns process workers. Each uses one Torch thread
  and sets the OpenMP, MKL, OpenBLAS and Torch thread variables to 1.
  Rank order and the acknowledgement cursor stay separate from the
  bounded submit cursor. Closing a stream discards speculative work.
- Training groups compatible views within each submitted update in
  windows of `shape_window` (32–64) with a `microbatch` ceiling of
  8–32. Exact rows, columns, context count and head must match.
  A partial group stays smaller. A four-table pilot update stays at
  four. No cross-update buffering or change to gradient weighting
  occurs. CPU stacking precedes pinned CUDA transfers with
  `non_blocking=True`.
- The 200-update probe uses `compile_fallback="eager"` to avoid compiler
  startup and shape specialization. Its timing measures eager throughput.
  Full CUDA A100 arms compile the tensor path with `dynamic=True`.
  Only after observing recompilation or reduced MFU, set
  `compile_fallback` to `recompiles` or `mfu-regression`. Static
  execution rounds the independent batch dimension up to a multiple
  of eight, discards duplicate outputs before loss and preserves exact
  row and feature counts. This can still specialize per distinct
  table shape. Padding rows or columns would change attention and
  feature grouping.
- CUDA scaled attention permits Flash or cuDNN only. The CPU reference
  test uses math attention. Parameters, LayerNorm and training loss
  remain FP32. The two AdamW paths agree on three CPU fixture losses.
  The test allows a 3e-5 absolute tolerance on key biases because
  softmax cancels constant key shifts. Other parameters use 1e-6.
- Checkpointing defaults on. For stage A only, set `stage="A"` and
  `stage_a_peak_gib` to the measured peak of a matching training run
  without recomputation. A value below 64 disables recomputation on
  1,024–4,096 rows. B and C retain checkpointing. A new shape, batch
  or model needs a fresh peak measurement.
- The CUDA training loop uses `Trainer.advance()`, which keeps detached
  scalars on device and drains them together every `log_every` updates,
  at checkpoints and on completion. The synchronous `step()` interface
  remains available for callers that require immediate metrics.
  Asynchronous device assertions detect nonfinite values. A failed
  device assertion may surface at a later synchronization and require
  a fresh process and restart from the last verified checkpoint.
