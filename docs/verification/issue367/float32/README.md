# G4 CPU verification for #367

The new `linear-fp32-v1` profile requests FP32 numeric generation across all 48 dataset families. The generator keeps class IDs, masks and indices discrete. Use `scripts/bench_family_speed.py --float32` to select it in the benchmark. The version changes random draws, numerical rounding, emitted values and potentially labels. Keep the existing recipe IDs for replay of older inventories.

The [small fixture audit](verify.csv) generated a 128 × 8 multiclass table from each production family with seed 173. All 48 returned FP32 inputs, latent scores and probabilities, matched exact regenerated tensors and survived an exact archive round trip. The audit saw no FP64 PyTorch output during generation. This does not inspect every NumPy temporary, Python scalar or external-library operation.

The four fitted-tree families pass FP32 arrays to sklearn and return FP32 scores. The fitted backend retains its internal double precision, including tree statistics. Frozen shape and topology controls, scalar hyperparameters and serialized metadata retain their versioned representations. Old dataset and benchmark profiles are unchanged. Existing size guards still apply, including the 1,024-row exact GP guard.

## CPU admission

Each cell counts training-eligible tables among 48 attempts. The size links include per-family generation time, process elapsed time, high-water RSS and exact refusal messages for each limit profile. Timeouts are separate from refusals. The production column uses calibrated graph admission.

| Rows × features | Default | Production | Groups | Production refusals | Production timeouts |
| --- | ---: | ---: | ---: | ---: | ---: |
| [4,096 × 256](results/4096x256.csv) | 21 | 36 | 5 | 12 | 0 |
| [4,096 × 512](results/4096x512.csv) | 11 | 32 | 5 | 15 | 1 |
| [10,240 × 512](results/10240x512.csv) | 8 | 28 | 5 | 19 | 1 |
| [25,000 × 512](results/25000x512.csv) | 7 | 26 | 5 | 20 | 2 |
| [60,000 × 256](results/60000x256.csv) | 17 | 27 | 5 | 21 | 0 |
| [60,000 × 512](results/60000x512.csv) | 7 | 22 | 5 | 25 | 1 |

At 25,000 × 512 the [summary](results/summary.csv) shows seven analytic, three causal, three graph, nine network and four tree families admitted. This clears the 20-family, five-group floor on this seed. It does not establish a sustained CPU rate or an A100 producer count.

All 576 worker receipts are retained in [results/raw](results/raw). After the first run began we updated graph construction precision and reran all 192 graph cases in a separate two-worker lane. Every graph result here uses the second lane, regardless of outcome. The other 384 cases use the first lane. A further code-only extraction moved the distance calculation and inspection RNG into separate files. The 120-second limit expired on four analytic composition and three graph GP cases across both profiles. Concurrent CPU load affects timing.

## Reproduction

Run from the project root using the existing CPU environment with `src` on PYTHONPATH. Use fresh output directories. The replay command reads saved measurements without launching workers.

```sh
python docs/verification/issue367/float32/verify.py > /tmp/float32-check.csv
python docs/verification/issue367/float32/census.py /tmp/float32-raw /tmp/float32-report
python docs/verification/issue367/float32/census.py --replay docs/verification/issue367/float32/results /tmp/float32-replay
(cd docs/verification/issue367/float32/results && sha256sum -c SHA256SUMS)
```
