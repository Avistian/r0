# Replay the Step 0b census

Use the repository Python environment on Linux. Run from the repository
root with the existing offline dependencies. No dataset, model, network
access or accelerator is required. The native benchmark also requires
the already available #366 TabICL checkout and its sibling
`upstream.tar.gz`. The [loader](../../../../scripts/mixture366/upstream.py)
checks the archive hash and exact prior sources before execution.
The pinned upstream commit is `0dbff3ec8fc68c123c87af77b0ea8b25cd2d23f3`.

## Rebuild tables from retained worker results

```bash
set -eu
D=docs/verification/issue367/admission
export PYTHONPATH="$PWD/src:$PWD/scripts/mixture366${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
OUT=$(mktemp -d)
(cd "$D/results" && sha256sum --quiet -c SHA256SUMS)
python "$D/report.py" "$D/results" "$OUT/recount"
diff -r "$D/results" "$OUT/recount"
```

The [report](report.py) reads every case in order, rejects changed
identities, missing or surplus records, checks completed shapes and
emits the paired CSVs. The retained JSON Lines files preserve worker
results with one additional `probe` field. Shards fit the repository
file limit. A completed call can still be narrower than requested.

## Generate a new CPU panel

Set `UPSTREAM` to the verified offline source directory. Use a new output
root. Each worker handles one request. The catalog controller runs up
to three at a time. Reduce the worker count on smaller hosts. Run
the commands in sequence for less contention. The retained run overlapped
the independent catalog, native and component probes on a shared host.

```bash
python "$D/census.py" "$OUT/catalog" --workers 3
python "$D/base.py" "$UPSTREAM" "$OUT/base"
python "$D/component.py" "$OUT/component"
python "$D/guards.py" "$OUT/aux"
python "$D/report.py" "$OUT" "$OUT/measured"
cat "$OUT/measured/summary.csv"
```

The [catalog wrapper](census.py) uses `bench_family_speed.run_case`
and its unchanged worker. Equivalent settings are `--all-families`,
`--seeds 1 --seed-start 173 --hash-only --timeout 120 --rss-mib 4096`,
both `--limits default` and `--limits production`, and
`--sizes 4096x256,4096x512,10240x512,25000x512,60000x256,60000x512`.
[Guard probes](guards.py) additionally run 25,000 × 256 for analytic
linear and test constructors around the 20,000-row boundary. Compare
admission, actual dimensions, array digests and errors. Clock readings
and memory high-water marks vary.

## Interpret the three probes

- **Catalog.** One regression table per family and shape with a 50%
  context share. Default uses `dataset_family_components`. Production
  uses [the existing production profile](../../../../src/r0/modules/generation/lib/production_components.py).
  Causal limits rise from 1M parameters and 256 MiB to 8M and 8 GiB,
  with a 2 GiB raw-record budget where supported. Production also
  changes the network hyperprior and I2 node law and requests the
  production linear version above 20,000 rows. This comparison cannot
  isolate the effect of memory alone. Both use a separate 4 GiB
  observed process RSS stop. Only exact, training-eligible completions
  count toward D8.
- **Base.** [The native probe](base.py) requests one CPU graph table
  at address 367 (seed 3,660,367) per case. Classification exercises
  the graph-augmented response. The seven [curved response laws](../../../../scripts/mixture366/robust_draws.py#L21)
  use 614 context rows, as in #366. Each response regenerates the same
  source address. The native generator can reduce active width and has
  opaque internal retries. There is no external retry, padding, clipping,
  ranking or quality selection. These paths expose no r0 causal budget.
  Here the default and raised columns compare **process RSS stops of
  2 and 4 GiB** with the same prior. These are harness settings.
- **Component.** [A separate CPU probe](component.py) supplies full-width
  Gaussian float32 inputs and ten-class integer labels (seed 367) to the
  same seven response functions with the same two RSS stops. This
  isolates response arithmetic when the native graph returns fewer
  columns. It never substitutes these inputs into the native results.
  Component-only success does not count as generator admission.

## Time and memory

`table_s` is catalog generation and validation time, native generation
through source verification and response, or just response arithmetic
on the fixture. The raw base receipts also separate native generation
and response times. `process_s` is wall time per attempt including
interpreter startup, imports and teardown. Use it for refusals where
no table was produced. Empty table time means unavailable, never zero.
`peak_rss_bytes` is the Linux worker high-water mark including imports.
For a killed process it is sampled every 50 ms. Every probe has a
120-second deadline. Errors preserve the worker refusal text. A timeout,
RSS stop or unexpected error is separate from a generator refusal.
