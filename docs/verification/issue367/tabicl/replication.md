# Can the same transformer benefit from more training?

**Yes on this synthetic sample.** Doubling exposure improved all three
task means at both sizes. Increasing the model from 241K to 1.93M
parameters at fixed exposure helped regression. It did not consistently
improve classification. The [single-model initialization change](optimization.md)
helped the larger model on both seeds.

Keep the 1.93M model with the label initialization as a development
candidate. The next step is a matched repeat on the corrected schema with
longer training contexts. Use the same learner across sources before
choosing the mixture. The current [#367](https://github.com/Avistian/r0/issues/367)
protocol still specifies a different reference learner. Changing it needs
a recorded decision and new matched runs, including Native.
[#35](https://github.com/Avistian/r0/issues/35) requires the frozen mixture
manifests. [#368](https://github.com/Avistian/r0/issues/368) checks interactions
and confirmation later. [#407](https://github.com/Avistian/r0/issues/407)
remains outside selection. No mixture is selected here. Performance against
pretrained TabICLv2 or Mitra remains unmeasured.

[Aggregate results](replication.json) · [Verification script](replicate.py) ·
[Full-size checks](#full-size-data-and-training-checks) · [Reproduction](#reproduce-locally)

## What was held fixed

One shared TabICLv2-style transformer makes each prediction. We kept the
[labels initialization](optimization.md#what-changed) and learning rate
0.0005 from the earlier screen. Each update uses four different synthetic
tables with 96 context rows and 32 queries each. AdamW accumulates gradients
over the four tables. No benchmark predictions or real data enter training.

At 768 updates the model has seen 3,072 tables and 98,304 query targets.
The four sources have equal shares. This blend exercises all four loaders.
It is an engineering choice and carries no evidence of mixture superiority.
Seed A is 36701. Seed B is 36702 and changes both initialization and training
order. Exactly 437 training sources occur in both samples. Within each seed
the ordered table identities match across sizes and initializations.

The first ten runs use the original context-based vocabulary. The two
longer runs extend seed A to 1,536 updates, 6,144 distinct tables and
196,608 query targets. They continue the optimizer, weights and history
at update 768. Both saw the same additional 3,072 tables. In particular,
changing the number of steps does not repeat the first schedule.
A [recovery test](../../../../tests/model/test_tabicl_schedule.py) checks
a short extended run against an uninterrupted one down to identical
inference arrays, AdamW state and metrics after another interruption.

The loader defect below motivated two final runs with the corrected
vocabulary, one per size with seed A. They start from scratch. Their table
IDs match seed A. Their schedule digests differ because the data contract
changed. We keep their results separate from the two-seed repeat.

### Separate validation slice

From synthetic block 94 skip the original 64 development tables and
the next 320 used in the [earlier check](optimization.md#separate-validation-check).
Score positions 384–767, zero-based. The 384 new tables include 96 per
source, with 41 binary, 192 multiclass and 151 regression tasks. Match IDs,
order, tasks and constant-predictor errors across every run. Check the
disjoint source hashes of the entire training, validation and reserved
streams. No outcomes from reserved block 95 are used. The extra slice
shares a generator block with the earlier validation work.

Each table counts once. Classification uses summed multiclass Brier score,
including both terms on binary tasks. Regression uses RMSE divided by
the context target standard deviation. Lower scores are better. The
constant control predicts context frequencies or the context mean.
The second control permutes the correspondence between rows and labels
three times per table while preserving the histogram. All rows stay in
the averages, including a regression table with constant error 9.56.

## Results on 384 additional tables

| Model | Initialization | Seed | Updates | Binary Brier | Multiclass Brier | Regression RMSE |
|---|---|---|---:|---:|---:|---:|
| Constant | | | | 0.42837 | 0.76413 | 1.09774 |
| 241K | Original | A | 768 | 0.29719 | 0.76437 | 0.90406 |
| 241K | Labels | A | 768 | 0.29577 | 0.68701 | 1.00276 |
| 241K | Original | B | 768 | 0.26154 | 0.74666 | 0.90238 |
| 241K | Labels | B | 768 | 0.30645 | 0.69331 | 0.99563 |
| 1.93M | Original | A | 768 | 0.45947 | 0.81223 | 1.09023 |
| 1.93M | Labels | A | 768 | 0.29071 | 0.69765 | 0.88484 |
| 1.93M | Original | B | 768 | 0.40732 | 0.79103 | 1.05348 |
| 1.93M | Labels | B | 768 | 0.31350 | 0.70027 | 0.92071 |
| 241K | Labels | A | 1,536 | 0.26420 | 0.66615 | 0.86745 |
| 1.93M | Labels | A | 1,536 | 0.25962 | 0.67151 | 0.80995 |
| 241K, v2 schedule | Labels | A | 768 | 0.29429 | 0.68681 | 1.01028 |
| 1.93M, v2 schedule | Labels | A | 768 | 0.28032 | 0.70287 | 0.91164 |

At 1.93M the label initialization reduced the two-seed mean error at
768 updates by 30.3% on binary, 12.8% on multiclass and 15.8% on regression.
The average paired difference favored this change on 29/41, 132/192 and
117/151 tables respectively. The 241K model behaved differently. It gained
on multiclass and lost on regression. Its binary scores varied by seed.

On the 1.93M long run, shuffling labels raised the errors to 0.46039,
0.79780 and 1.11118. The correct labels gave lower error on 38/41,
166/192 and 140/151 tables. This is evidence for learning from row-label
pairs beyond estimating the label distribution.

With the corrected v2 vocabulary the 1.93M checkpoint also beat both
controls on the 384 tables for each task. On the five binary tasks of
the original validation set its Brier score was 0.48448 against a
constant score of 0.48186. This sensitivity to the validation sample
is one reason to retain the larger check and repeat the corrected run.
The two-seed and doubled-exposure results are specific to version 1.

### How certain are the differences?

Positive differences favor the second condition. For the first two
rows, average the two paired differences on each table before resampling.
The other rows use seed A only. Intervals are the 2.5th and 97.5th
percentiles from 10,000 paired within-task bootstrap draws with NumPy
seed 36701. They describe variation over these validation tables. They
exclude training seed, generator block and model selection uncertainty.

| Change | Binary | Multiclass | Regression |
|---|---:|---:|---:|
| 1.93M original → labels | +.1313 [.0821, .1812] | +.1027 [.0805, .1263] | +.1691 [.1361, .2031] |
| 241K → 1.93M, labels, 768 | −.0010 [−.0198, .0188] | −.0088 [−.0165, −.0008] | +.0964 [.0778, .1154] |
| 241K, 768 → 1,536 | +.0316 [.0057, .0577] | +.0209 [.0105, .0315] | +.1353 [.1050, .1662] |
| 1.93M, 768 → 1,536 | +.0311 [.0083, .0538] | +.0261 [.0174, .0347] | +.0749 [.0556, .0968] |
| 241K → 1.93M, labels, 1,536 | +.0046 [−.0174, .0256] | −.0054 [−.0154, .0047] | +.0575 [.0333, .0846] |

At the longer exposure, the larger model won on 103/151 regression
tables. The median paired reduction was 0.04646. The classification
intervals include zero. Additional training changes both the number of
optimizer steps and the number of distinct tables. Their separate
contributions are unknown.

### Longer context at inference

The [context check](check_context_length.py) takes the original 64
development tables. The middle column adds context while holding the
32 query identities and the short-context regression denominator fixed.
The last column scores all 1,024 queries with the full-context denominator.
Cells list binary, multiclass and regression errors in that order.

| Seed A, labels | 96 context, 32 queries | 3,072 context, same 32 | 3,072 context, 1,024 queries |
|---|---|---|---|
| 241K, 768 | .48253 / .72710 / .94884 | .43850 / .68842 / .93776 | .42229 / .69267 / .92578 |
| 1.93M, 768 | .43923 / .71606 / .81705 | .39828 / .69841 / .79469 | .39710 / .70484 / .79651 |
| 241K, 1,536 | .41616 / .70753 / .78647 | .36761 / .67084 / .75372 | .41930 / .66327 / .74640 |
| 1.93M, 1,536 | .41179 / .69224 / .74456 | .40419 / .69052 / .73304 | .40029 / .70093 / .72265 |

The full-length constant scores are .46453 / .79312 / .99618.
Only five development tables are binary. Longer context improved each
mean on the fixed queries, sometimes only slightly. None of these
checkpoints was pretrained on 3,072-row contexts.

## Full-size data and training checks

### Class vocabulary

The original loader pruned the vocabulary to labels found in the 3,072
context rows, then checked every one of the 1,024 query labels before
taking the requested prefix. On training table 5,076 this stopped the
long 241K run. Class 7 appeared at query offsets 659 and 935, outside
the first 32 scored queries. The same issue occurred on table 5,524.
Both tables come from Equal-weight.

- Read the complete file with its source schema and verify its payload
  hash. Take the requested query prefix before checking a reduced
  vocabulary. For capacity-only sources the vocabulary still comes
  exclusively from context. Fail if a scored target is outside it.
- New mixture CLI runs use schedule version 2. Equal-weight declares
  actual per-task classes, including labels absent from context. Keep that
  schema, preserving its order. Sample representatives only of observed
  context classes. Native, History and Nine-wide declare output capacity
  and keep the context-derived behavior. Tests vary the query labels and
  verify the predictor inputs stay fixed.
- For historical runs, keep the version 1 vocabulary policy. Resume and
  extension infer the version from the original schedule. After the fix
  the two long runs continued from update 1,152 for 241K and 1,024 for
  1.93M. Neither used the unscored suffix. No table was replaced or skipped.

[Full loader replay](check_loader.py) used 6,144 tables, 1,536 per
source, with 3,072 context and 1,024 query rows. The v2 schedule digest
was `9c9acb025b2a6ed50a5354e0db8230eb88e3f917f6856b83463e5dd4bf46d2ad`.
In 57 cases at least one declared class was absent from context. Two
tables had query-only labels. With the initialized 1.93M model, all
targets on those tables contributed to finite cross-entropy and gradients.

| Training position, one-based | Features | Query-only targets | Loss | Gradient norm |
|---|---:|---:|---:|---:|
| 5,076 | 32 | 2 | 1.45373 | 24.19112 |
| 5,524 | 16 | 3 | 1.40568 | 11.65252 |

### Memory at full width

The opt-in `--checkpoint-activations` flag trades compute for memory.
During one training pass it groups eight independent columns at a time
and recomputes the column and row stacks during backward. Row attention
still sees every feature in the row. In-context attention sees all context
rows. The original module layout is restored before clipping, optimizer
steps, validation and serialization. This flag is recorded in the training
plan. All twelve learning runs above used ordinary training.

[Width check](check_width.py) used the first 512-feature History training
table, a regression task with ID
`fb39839397e35b36f3b0a6d6512c01200bf48061c5db90a5262e34307b31a791`.
On the 96/32 split, outputs and all 225 active gradient tensors agreed
with ordinary training at absolute tolerance 1e-5 and relative tolerance
1e-4. The largest absolute gradient difference was 2.89e-8.

| 1.93M CPU, full 3,072/1,024 split | Update seconds | Peak process RSS | Loss | Gradient norm |
|---|---:|---:|---:|---:|
| Single 512-feature History table | 180.42 | 2.49 GiB | 0.35967 | 1.86547 |
| Four tables with 14, 64, 64 and 32 features | 55.77 | 1.42 GiB | 0.74840 | 3.99920 |

Both steps updated weights with AdamW. The second check used the training
CLI with validation at steps 0 and 1, checkpoint, NPZ export and reload.
The first measures forward through optimizer step. The second also includes
reading the training tables. RSS is the maximum across the entire process,
including setup and checks. Each was one observation on a shared CPU.
The task mix differs between rows. These measurements cannot establish
a speedup, a memory reduction versus ordinary training, GPU resource
requirements or a cost forecast.

## Reproduce locally

Use an existing project environment. Set `S1` to the directory holding
the four pinned synthetic pools and `OUT` to a new output root. Run the
following from the repository root in Bash. No hosted resources are used.

```bash
set -e
export PYTHONPATH="$PWD/src:$PWD/scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
DOC=docs/verification/issue367/tabicl
mkdir -p "$OUT"
sources=native,history,nine-wide,equal-weight

run_condition() {
    local name="$1" profile="$2" seed="$3" steps="$4"
    shift 4
    local run="$OUT/$name"
    python -m mixture367.tabicl_train --pool "$S1" --out "$run" \
        --mixture "$sources" --profile "$profile" --seed "$seed" \
        --batch 4 --context 96 --queries 32 --lr 0.0005 \
        --steps "$steps" --interval 128 --validation 64 "$@"
    python -m mixture367.tabicl_eval --pool "$S1" --run "$run" \
        --check-context --out "$run/validation-check.json"
    python -m mixture367.tabicl_eval --pool "$S1" --run "$run" \
        --check-context --skip-extra 320 --extra-validation 384 \
        --out "$OUT/$name-panel.json"
}

for letter in a b; do
    seed=36701
    if [[ "$letter" == b ]]; then seed=36702; fi
    init=()
    if [[ "$letter" == b ]]; then init=(--init default); fi
    run_condition "original-$letter" small "$seed" 768 --schedule-version 1 "${init[@]}"
    run_condition "tiny-original-$letter" cpu "$seed" 768 --schedule-version 1 "${init[@]}"
    run_condition "small-$letter" small "$seed" 768 --schedule-version 1 --init labels
    run_condition "tiny-$letter" cpu "$seed" 768 --schedule-version 1 --init labels
done

for name in small tiny; do
    profile=small
    if [[ "$name" == tiny ]]; then profile=cpu; fi
    run_condition "$name-long" "$profile" 36701 1536 --init labels --extend-from "$OUT/$name-a"
    run_condition "$name-v2" "$profile" 36701 768 --init labels --schedule-version 2
    for run in "$name-a" "$name-long"; do
        python "$DOC/check_context_length.py" --pool "$S1" --run "$OUT/$run" \
            --out "$OUT/$run-length.json"
    done
done
python "$DOC/replicate.py" --pool "$S1" --runs "$OUT" --out "$OUT/replication.json"
python "$DOC/check_loader.py" --pool "$S1" --out "$OUT/full-check.json"
/usr/bin/time -v python "$DOC/check_width.py" --pool "$S1"
/usr/bin/time -v python -m mixture367.tabicl_train --pool "$S1" --out "$OUT/full-step" \
    --mixture "$sources" --profile small --seed 36701 --init labels --lr 0.0005 \
    --context 3072 --queries 1024 --steps 1 --interval 1 --validation 4 --batch 4 \
    --checkpoint-activations
```

The early default runs omitted `--init`, which is numerically equivalent
to `--init default`. Keep the original argument list for exact plan matching.
`--extend-from` requires a finished shorter mixture run, a new destination
and the same recipe. Only the total steps may grow. Use `--resume` in the
destination after an interruption. Checkpoints bind the entire plan and
parent digest. Only load trusted local training artifacts.
