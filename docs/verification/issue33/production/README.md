# #33 production evidence

**Start the next comparison with eight ready-first producers and keep sixteen as a challenger.** Eight won all three paired comparisons against eight ordered workers. The measured queue drained, so the short run cannot establish sustained supply. For [#352](https://github.com/Avistian/r0/issues/352), repeat on the mix selected in [#366](https://github.com/Avistian/r0/issues/366) before choosing production capacity.

## A100 80 GB training

Both downloads qualified as `ROLLING_SCALING_ONLY`. Each [repeat](training.csv) had two warmup updates and 22 measured updates of four datasets. Across three repeats at `5a604d71`, median ordered throughput for 1, 2, 4, 8 and 16 workers was 0.186, 0.375, 0.696, 0.905 and 0.981 datasets/s. Input waits were 79.2%, 63.7%, 36.3%, 20.1% and 5.9%. Precomputed compact reached 1.142/s.

The separate `f946270a` comparison reached 1.094/s on compact. [Rolling medians](medians.csv) below use three repeats per row. Active supply divides 88 live publications by time from first live worker start to last publication. Ready counts exclude the eight warmup inputs. The last column prices one CPU preparation step and GPU training step, including warmup.

| Producers | Policy | Consumed/s | Input wait | Active supply/s | Ready after warmup | CPU prepare s | GPU train s | Step pair USD |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 8 | ordered | 0.750 | 30.47% | 0.956 | 14 | 119.9 | 264.8 | 0.552 |
| 8 | ready-first | 1.055 | 1.73% | 0.955 | 14 | 119.4 | 230.3 | 0.495 |
| 16 | ordered | 0.885 | 8.92% | 1.449 | 46 | 230.5 | 370.8 | 0.830 |
| 16 | ready-first | 0.946 | 1.18% | 1.444 | 47 | 229.0 | 361.1 | 0.814 |

Eight ready-first workers changed 22 batches per repeat and shifted family counts by up to three at a batch boundary. All twelve rolling [cases](cases.csv) used identical per-index content and reclaimed all 96 archives. Eight ready-first workers had 14 queued inputs when timing began and published just 0.887/s during measurement. Sixteen produced faster than compact consumption over their active window, with a larger startup cost.

The eight prepared inputs occupied 0.01862 GiB and took 6.17 / 6.09 producer seconds at 8 / 16 ready-first workers. Against [frozen compact update deadlines](demand-compact.csv), staging every specifically late ID as well would imply 16–20 / 12–13 upfront inputs. These are counterfactual counts. They assume unchanged arrivals and batch identities. Actual, compact and cold clocks use recorded starts, compact starts and compact starts with the live producer head start removed, respectively. Test prefill and slow-tail waits over many checkpoint rotations.

Both packets peaked at 5,615 of 81,920 MiB in sampled device memory. Samples can miss peaks. Sweep batch size and shape with a memory reserve, track targets/s, quality and delivery wait, and retest supply as demand rises.

## Sizing scenarios, USD

These [illustrations](scenarios.csv) assume a single pass and unchanged task shapes. **No production minimum, spending cap or settled bill follows from them.**

| Tasks | Mode | Upfront | Disk GiB | CPU prep h | GPU h | Modeled USD |
|---:|---|---:|---:|---:|---:|---:|
| 100k | ready 8 | 8 | 0.184 | 0.033 | 29.14 | 187.22 |
| 100k | ready 16 | 8 | 0.196 | 0.064 | 29.43 | 189.06 |
| 100k | all compact | 100k | 232.75 | 348.14 | 25.39 | 1,319.12 |
| 1M | ready 8 | 8 | 0.184 | 0.033 | 291.05 | 1,758.98 |
| 1M | ready 16 | 8 | 0.196 | 0.064 | 293.64 | 1,774.63 |
| 1M | all compact | 1M | 2,327.52 | 3,481.42 | 253.87 | 13,147.11 |

* Rolling assumes one measured preparation, a constant median observed spool peak and a single GPU startup. The remaining draws run at the lower of active supply and measured consumption. A growing ledger, checkpoints or slower families could invalidate this assumption.
* All compact scales 239,918,958 payload bytes and 1,203.18 CPU seconds per 96 tasks. This deliberately repeats the entire serial replay preparation, inventory audit, dimension check and export. Amortizing setup or parallel preparation could change the result considerably. GPU time uses compact throughput plus one startup.
* Frozen packet rates are $3.312/CPU allocation hour, $6.0012/GPU allocation hour and $0.000125/GiB-hour for GPU time plus 24 hours. Each scenario adds $10.24 transfer and $2 image allowances. Storage excludes intermediate replay, preparation time, logs and checkpoints. No retries, idle time or credits are modeled. The complete batching experiment's two function durations imply $10.55 compute at these rates.

## CPU delivery and recovery

[21 matched training cases](delivery.csv) used 12 distinct linear regression draws, 64 rows, four features, batch four and four passes. The independent packet audit checked 16,128 query targets and 162 retained archives. A fitting cache avoided 36 of 48 generations, a quarter-budget cache avoided nine, and a fresh pass avoided none. No saved or cached mode beat streaming on all three paired four-pass timings. First and four-pass seconds include preparation inside the worker. Warm seconds average passes 2–4. Allocation includes process overhead. OS caches were left intact. Repeat this comparison on the chosen GPU workload.

[Ready-first restart evidence](recovery.json) at `929b6ca2` exposed a shutdown race. Two producers and a real CPU learner resumed at step 7. Immediate close after checkpoint 16 interrupted draw 78 and the next step refused to retry. Waiting for zero in-flight draws and a full or exhausted spool before closing allowed both resumes. All 96 archives were reclaimed across 11 checkpoints, spool peak was 121,590 / 196,608 bytes and model and optimizer matched uninterrupted replay exactly. Neither witness naturally reordered draws. This historical control leaves forced interruption and long-run GPU recovery open.

## Offline verification

Run from the repository root with Python 3.11+ and assertions enabled. The first command only needs the public summaries. Rebuilding CSVs writes into a fresh temporary directory. The downloaded packet roots contain both result files and snapshot directories, with pricing two levels above. Rehashing verified 519 CPU / 728 GPU files for scaling and 477 / 659 for batching. Raw downloads, hardware identifiers and local paths stay private.

```sh
evidence="$PWD/docs/verification/issue33/production"
(cd "$evidence" && python3 -B verify.py)
work=$(mktemp -d)
# Set SCALING and BATCHING to absolute paths of existing protocol directories.
(cd "$work" && python3 -B "$evidence/scenarios.py" "$SCALING" "$BATCHING")
for file in training cases medians demand-actual demand-compact demand-cold scenarios; do
  cmp "$work/$file.csv" "$evidence/$file.csv" || exit 1
done
```

For a new CPU run, use the repository Python environment. The original source came from `929b6ca2` via PYTHONPATH. Its benchmark recorded the enclosing output checkout `76503b13` as Git HEAD. Consult the imported source revision when reproducing. Timings and pilot choices can vary.

```sh
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python "$evidence/delivery.py" configure "$work/input.json"
python scripts/delivery_benchmark.py --target-run "$work/input.json" --device cpu \
  --seconds 660 --repetitions 3 --out "$work/comparison"
python scripts/audit_delivery_packet.py "$work/comparison"
(cd "$work" && python "$evidence/delivery.py" summarize comparison)
python -m pytest tests/delivery/test_ready_first.py tests/training/test_rolling_delivery.py
```
