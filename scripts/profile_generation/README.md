# Bounded generation diagnostic

`run.py` measures the existing implementation; it does not introduce a GPU backend.
The schedule contains all 48 dataset-family catalog assemblies in regression,
binary and multiclass modes, plus 11 existing bare GPU qualification routes.
This covers 155 requests, not every possible constructor, composition or parameter.

Each request uses the same seed/task identity on CPU and CUDA. Timings separate
request admission, generation, receipt validation, archive save and archive reload.
CUDA timings synchronize before and after each stage. Archive round trips and
CPU/CUDA tables are compared (floating tolerance 1e-10; integer values exact).
Regressions and reference routes additionally receive CPU cProfile captures;
profile overhead is excluded from unprofiled stage timings. Operator profiling
on linear/network CUDA requests distinguishes CUDA activity from output placement.

A separate end-to-end sweep runs eight 256-row, 16-feature tasks through the public
persistence API with 1, 2 and 4 workers. Sorted complete table hashes must match
serial output on the same device. Workers are threads, not vectorized GPU batches.
One timed batch per setting is diagnostic evidence, not a steady-state estimate.
Catalog requests are intentionally tiny (16 rows, three features), so they test
route capability and overhead rather than GPU saturation. Reference shapes vary.

CPU smoke (no network or cloud):

```sh
PYTHONPATH=src .venv/bin/python scripts/profile_generation/run.py \
  --smoke --out outputs/profile-smoke-new
```

The explicitly authorized Modal adapter requires `R0_PROFILE_SOURCE` and
`R0_PROFILE_PAYLOAD`. Supply an isolated `git archive` of the exact source's
`src/`, `configs/`, this directory and `scripts/qualify_gpu_generation/cases.py`.
Do not mount the working directory, credentials or unrelated output archives.
Retain a per-file SHA256 manifest and the commit identity before submission.

Limits: one T4, four CPU cores, 8 GiB RAM, one container, zero function retries,
900-second function timeout, 180-second startup timeout, two-second idle window,
and an 840-second child-process timeout. Route and global phase caps retain
explicit errors/skips. A child timeout returns partial evidence. The returned
archive is bounded to 128 MB uncompressed. The adapter writes its app/source
submission claim before calling the remote function. An uncertain invocation
must be investigated by app identity rather than automatically resubmitted.

Image build/startup are outside benchmark timings; billed cost is NOT_MEASURED.
Raw results include archives, CPU profiles, the complete proposal schedule,
stage events and environment. Preserve failures and refused routes in reports.
No training, real-data download, precision change or silent device fallback occurs.

If the global cap leaves requests unrun, a separately identified bounded submission
can cover the remaining case interval with `--start-case N --stop-case M`.
`--skip-parallel` suppresses the additional operator/concurrency sweeps. Preserve
both receipts and the original NOT_RUN records; do not convert failures into passes
by retrying them. A repeated CPU control needed for an incomplete CPU/CUDA pair
must be identified when combining results. The complete schedule remains retained
and the selected interval is recorded in environment/submission metadata.

`summarize.py RAW_DIRECTORY NEW_REPORT_DIRECTORY` retains compressed original
events and schedule, emits readable matrix shards, and counts all result states.
Its smoke check includes unavailable CUDA and intentionally skipped parallel runs.
