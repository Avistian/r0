# Compact transport CPU measurement

2026-12-11, shared local CPU host, one numerical thread. Source hashes, exact
manifests, receipts and three alternating-order read trials are retained here,
split by JSON field. No GPU execution or OS-cache eviction. Generation timings
are single draws, not distribution estimates. File bytes exclude separately
reported receipts and consumption logs; full replay data remains on CPU storage.

| Workload | Replay data bytes | Compact data bytes | Median read time, replay | Median read time, compact |
| --- | ---: | ---: | ---: | ---: |
| Eight engineering strata | 210174 | 71269 | 0.074760 s | 0.008982 s |
| Graph/linear pair, each 1024×64 | 3620069 | 1256920 | 1.921541 s | 0.038051 s |

The graph task alone shrank from 3,069,441 to 628,302 bytes. Its measured generation
was 5.464 s. The linear task grew from 550,628 to 628,618 bytes; generation was
0.00395 s. Removing provenance helps rich generators most. These are warm-cache
CPU reads including validation and acknowledgement; not cold-disk or GPU supply
qualification. Opening verification is recorded separately in `*-timings.json`.

Reproduce with the deliberately reused environment:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv \
python3 scripts/run_check.py python scripts/benchmark_prepared_transport.py \
  --out /tmp/transport-fresh
```

For the 1024×64 pair, put the retained `1024x64-manifest.json` into a JSON object
under the key `manifest`, then pass that file using `--config`. Use a fresh output
directory. To run on another machine, select its existing environment. No network
or cloud operation is involved. The driver is `scripts/benchmark_prepared_transport.py`.

Tests at the public delivery seam compare every episode, preserve cursor restore,
consume without replay files, reject corrupt/missing inputs and enforce staging
capacity. Four batched optimizer updates produced exactly identical model and
optimizer states for archive and compact readers. This is training-path parity,
not a learning-quality claim.
