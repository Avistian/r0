# Fresh single-worker CPU replay

The pinned external generator reproduced the 3,600 raw input and target
hashes for blocks 32–34. All 3,600 identities, acceptance decisions and
delivery decisions matched. Each block used a new process and wrote
its own selection before opening the original delivery ledger.
The replay loaded the ranking library from retained historical and
development records. The run did not regenerate those fitting records.

| Block | Accepted | Delivered | Upstream median s | Wall s | CPU s | Delivered/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [32](32.json) | 1,195 | 1,008 | 0.169 | 785.27 | 577.08 | 1.284 |
| [33](33.json) | 1,194 | 1,008 | 0.159 | 659.75 | 537.70 | 1.528 |
| [34](34.json) | 1,195 | 1,008 | 0.129 | 580.62 | 512.07 | 1.736 |

Combined throughput was 3,024 / 2,025.65 = 1.493 delivered tables/s.
Each run used a single generation worker with one thread while other
search jobs ran on the host. Observed process high-water RSS reached
1,137,364 KiB. The raw spool totaled 464.70 MiB for all three blocks.
These are raw, uncompressed NumPy archives and source metadata, before
the response transformations. Output training shard size, reserved
memory and GPU consumption were not measured.

The timed region starts before the upstream source check, after Python
imports and recipe verification. It includes upstream generation and
disk writes, supplement processing, context-only routing, filtering,
episode construction for accepted proposals, descriptor calculation,
loading the fitting library, ranking and writing the delivery ledger.
It excludes verification against earlier decisions, benchmark audits,
serialization of training shards, loading by a trainer and GPU work.
Upstream internal retries remain opaque. The I2 implementation has
its own timing gate. Full-inventory selection creates a startup delay
even when the average generation rate looks favorable.

From the [replay environment](../../run.md), with a new destination
for each execution and the verified local upstream checkout, run

```bash
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
sha=037d2309a974b92a810a258d5e4b4c46df8db234703420ec949902845d6522c4
for j in 32 33 34; do
  python "$S/bulk_replay.py" "$sha" "$UPSTREAM" "$O" "$W" "$O/bulk-nine$j" "$j"
done
```
