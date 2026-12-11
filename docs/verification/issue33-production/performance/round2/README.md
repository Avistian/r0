# Second optimization round: identical draws

All 102 worker trials completed with identical arrays, recipe and task identity,
and archive-member hashes across each family. Three alternating before/after
trials repeat the same regression draw at **1,024 rows × 64 features**, seed 173,
one numerical thread. These are the 17 families above one second in the earlier
census, not every generator or seed.

The second round improves several graph families, but **none of these draws
reaches one second**. Graph/motif becomes slower: 5.721 → 6.334 s median, a
10.7% increase, with all candidate trials slower than every baseline trial.
Composition, graph/GP and analytic/GP show no improvement. Do not describe this
as a universal speedup. Motif needs separate diagnosis; these original results
remain evidence even if a subsequent repair is measured.

## Paired second-round measurements

Seconds include generation and full validation. Imports, hashing and archive
serialization are excluded and retained separately in each raw JSON. Ratios are
baseline median divided by candidate median; values below 1 indicate slower
candidate medians. Three repeats are descriptive, not a significance test.

| Family | Before median (s) | After median (s) | Before/after | Before range (s) | After range (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| graph/em | 1.536 | 1.301 | 1.18× | 1.463–1.620 | 1.266–1.348 |
| analytic/composition | 2.185 | 2.272 | 0.96× | 2.142–2.311 | 2.255–2.272 |
| graph/disc | 2.401 | 1.863 | 1.29× | 2.237–2.431 | 1.834–1.930 |
| graph/lin | 1.893 | 1.351 | 1.40× | 1.799–1.899 | 1.335–1.430 |
| graph/mlp | 2.233 | 1.678 | 1.33× | 2.071–2.246 | 1.597–1.760 |
| graph/gp | 5.452 | 5.733 | 0.95× | 5.215–5.722 | 5.312–5.798 |
| graph/source-i2 | 3.694 | 3.569 | 1.04× | 3.679–4.195 | 3.438–3.749 |
| graph/parents-tabiclv2 | 2.583 | 2.166 | 1.19× | 2.536–2.597 | 2.145–2.196 |
| graph/parents-extension | 2.672 | 2.168 | 1.23× | 2.626–2.705 | 2.128–2.203 |
| graph/mixed | 2.461 | 1.934 | 1.27× | 2.312–2.465 | 1.908–1.975 |
| graph/attachment | 2.555 | 2.041 | 1.25× | 2.481–2.816 | 1.964–2.076 |
| graph/pipeline | 3.626 | 2.964 | 1.22× | 3.621–3.636 | 2.891–3.085 |
| graph/motif | 5.721 | 6.334 | 0.90× | 5.710–5.889 | 6.224–6.475 |
| graph/parents-mitra2 | 3.748 | 2.877 | 1.30× | 3.647–3.842 | 2.819–2.981 |
| graph/prod | 11.240 | 10.629 | 1.06× | 11.230–11.652 | 10.475–10.846 |
| graph/quad | 14.571 | 13.631 | 1.07× | 14.194–14.634 | 13.496–14.334 |
| analytic/gp | 20.921 | 20.919 | 1.00× | 20.823–22.142 | 20.661–21.294 |

The report field `ranges_separated` means every candidate trial is **faster**
than every baseline trial. Its false value for motif does not imply overlapping
ranges: motif has separated ranges in the slower direction.

## Progress across separately measured rounds

These columns retain the actual medians from [round 1](../round1/README.md) and
this round. Round 1 final and round 2 initial results are separate runs of the
same corrected first-round implementation; differences expose measurement
variation. Do not multiply the ratios or infer a new paired cumulative speedup.

| Family | Round 1 initial (s) | Round 1 final (s) | Round 2 initial (s) | Round 2 final (s) |
| --- | ---: | ---: | ---: | ---: |
| graph/em | 2.014 | 1.533 | 1.536 | 1.301 |
| analytic/composition | 2.155 | 2.193 | 2.185 | 2.272 |
| graph/disc | 3.861 | 2.221 | 2.401 | 1.863 |
| graph/lin | 4.633 | 1.875 | 1.893 | 1.351 |
| graph/mlp | 4.453 | 2.077 | 2.233 | 1.678 |
| graph/gp | 5.189 | 5.230 | 5.452 | 5.733 |
| graph/source-i2 | 6.145 | 3.509 | 3.694 | 3.569 |
| graph/parents-tabiclv2 | 6.292 | 2.569 | 2.583 | 2.166 |
| graph/parents-extension | 6.252 | 2.486 | 2.672 | 2.168 |
| graph/mixed | 6.987 | 2.400 | 2.461 | 1.934 |
| graph/attachment | 7.898 | 2.455 | 2.555 | 2.041 |
| graph/pipeline | 8.053 | 3.458 | 3.626 | 2.964 |
| graph/motif | 10.571 | 5.589 | 5.721 | 6.334 |
| graph/parents-mitra2 | 13.115 | 3.550 | 3.748 | 2.877 |
| graph/prod | 16.379 | 10.995 | 11.240 | 10.629 |
| graph/quad | 33.265 | 14.147 | 14.571 | 13.631 |
| analytic/gp | 21.792 | 19.899 | 20.921 | 20.919 |

## Source identity and reproduction

- Before: `e0f564bbc50ee9dfeb4c9430c4390e339db85d52`.
- After: `2918023de00f3e1cccb5a576c149041df30a7485`.
- Driver SHA-256: `90b40685c8937c36a83c5aa51c703491f072fa703fa73ea710b0963cba5e10f3`.
- Worker SHA-256: `88e03d9c73f9911d04735bdcf801f19362b10c9adbce858df3845a9541451b34`.
- Python: 3.12.3; Linux WSL2 aarch64; 12 visible CPUs.
- Worker RSS allowance: 4 GiB; timeout: 120 seconds per worker.

[report.json](report.json) retains Python-tree hashes, order, settings and all
raw-record names. The driver checked unchanged source identities after the run.
The retained [driver](compare_generation_speed.py.txt) and
[worker](bench_family_speed.py.txt) are historical source snapshots for provenance;
run the supported scripts from matching checkouts. Dataset shapes, distributions,
admission limits and validation coverage were not reduced.

Create separate before/after checkouts at the exact commits above with the same
dependency environment. From an environment containing this repository’s dependencies,
substitute their paths and a new output directory:

```bash
python scripts/compare_generation_speed.py \
  --before /path/to/e0f564bb-checkout \
  --after /path/to/2918023d-checkout \
  --out /path/to/new-round2-output \
  --rows 1024 --features 64 --seed 173 --repeats 3 --timeout 120 \
  --families graph/em analytic/composition graph/disc graph/lin graph/mlp graph/gp graph/source-i2 graph/parents-tabiclv2 graph/parents-extension graph/mixed graph/attachment graph/pipeline graph/motif graph/parents-mitra2 graph/prod graph/quad analytic/gp
```

No profilers or competing agent tests ran during the retained timing window.
This is CPU generation evidence, not A100 supply qualification, maximum dataset
size qualification, or a disk-reservoir estimate. The official TabICLv2 comparison
is separate: neither the historical 0.22/0.19 s figures nor a different prior law
is a fair divisor for this table. Official-source integration remains
[deferred design](../deferred-official-source-design.md) until comparison work finishes.
