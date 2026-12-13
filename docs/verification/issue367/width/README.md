# Step 0a · CPU width pre-flight

`LearnerConfig.a100(scale="small", max_features=512)` admits the complete
History schedule. The factory still defaults to 256 at every scale.
Reference profiles still stop at 128. Both public packing paths refuse
513 columns under the 512 profile.

## Prepared data

[Per-pair results](pairs.csv) cover 24 prepared pairs from
[#390](https://github.com/Avistian/r0/pull/390), blocks 48–63.
Each arm has eight pairs of 2,016 tasks. Count slots within each arm
because arms can share tasks. No selection, replacement or clipping occurred.

| Arm | Classification | Regression | Max width | Above 256 | Packed at 512 | Refused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Revised split (`primary`) | 10,464 | 5,664 | 96 | 0 | 16,128 | 0 |
| Nine-wide (`nine`) | 10,464 | 5,664 | 96 | 0 | 16,128 | 0 |
| History | 10,752 | 5,376 | 512 | 240 | 16,128 | 0 |

All 48,384 packed numeric tensors were finite and retained their full
1,024 rows and observed widths. The replay checked the 256-feature default
again on every input above 256. All 240 refusals matched the earlier
History records by position, identity and width. The reader resumed at
1,000 acknowledgements with eight pending tasks, changing from one to
two readers. The audit reconciled all 24 sequences with the original
ledgers. No learner update ran in the replay. A100 memory, throughput
and 60,000-row feasibility remain **NOT MEASURED**.

## Parameters

The column embedding gains one row per additional feature slot.
Changing the limit changes its tensor shape. Use matching profile widths
for checkpoint replay.

| Scale | Default 256 | Explicit 512 |
| --- | ---: | ---: |
| Pilot | 443,479 | 451,671 |
| Small | 7,030,775 | 7,047,159 |
| Medium | 27,783,031 | 27,815,799 |
| Target | 53,028,727 | 53,061,495 |

From the repository root in the project environment, count actual CPU parameters.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python - <<'PY'
import torch
from r0.modules.model import LearnerConfig, TinyLearner

for scale in ("pilot", "small", "medium", "target"):
    for width in (256, 512):
        config = LearnerConfig.a100(scale=scale, max_features=width)
        if width == 256:
            assert config == LearnerConfig.a100(scale=scale)
        model = TinyLearner(config, rng=torch.Generator().manual_seed(367))
        print(scale, width, sum(p.numel() for p in model.parameters()))
        del model
PY
```

## Offline replay

Set `O` to the retained #366 overnight directory with the original
`split-final-*`, `three-arms`, receipts and proposal ledgers. The
[replay](../../../../scripts/mixture367/replay_width.py) reads local
payloads through the public reader. Run with assertions enabled.

```bash
set -eu
S=scripts/mixture367
D=docs/verification/issue367/width
OUT=$(mktemp -d)
for arm in primary nine history; do
  python "$S/replay_width.py" "$O" "$O/three-arms" "$arm" "$OUT"
done
python "$S/audit_width.py" "$O/three-arms" "$OUT" > "$OUT/pairs.csv"
cmp "$OUT/pairs.csv" "$D/pairs.csv"
```

For a smaller [event recount](../../../../scripts/mixture367/audit_width.py),
the operator archive `r0-367-width-4e1043cf.zip` contains prior checks,
new per-pair receipts and both reader event streams. It excludes payloads.
Verify SHA-256 `4e1043cf1cae7d3a485d190b6d0d4303be1ebea201635f9c863b1c7c50240117`.
After extraction into `R`, run the following from the repository root.

```bash
python scripts/mixture367/audit_width.py "$R/control" "$R/replay" > "$R/recount.csv"
cmp "$R/recount.csv" docs/verification/issue367/width/pairs.csv
```
