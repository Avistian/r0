# Reproduce the difficulty search and compact storage audit

Use the [previous verification environment](../robust/run.md) with the
same pinned upstream snapshot and thread limits. B is the previous run's
raw output directory. Set UP, LAB_CACHE, CACHE, CLS, REG and ARENA as in
that protocol. The storage and regression audits require the previous
36740 and 36710–36730 evidence respectively. Real inputs stay local.

```bash
set -eu
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
S=scripts/mixture366
D=$(mktemp -d)
echo "$D"
python "$S/difficulty_draw.py" "$D" "$B"
for seed in 36710 36720 36730 36740; do
  python "$S/difficulty_search.py" "$D" "$B" --seed "$seed"
done
python "$S/difficulty_search.py" "$D" "$B"
python "$S/upstream.py" "$UP" "$D/native" --start 51648 --count 7200 --workers 7
python "$S/difficulty_draw.py" "$D" "$B" --fresh
python "$S/difficulty_confirm.py" "$D" "$B"
python "$S/difficulty_audit.py" "$D" "$B"
python "$S/difficulty_audit.py" "$D" "$B" --external "$LAB_CACHE" "$CACHE" "$CLS" "$REG" "$ARENA"
python "$S/regression_audit.py" "$B" "$LAB_CACHE" "$CACHE" "$D/regression.json"
python "$S/difficulty_storage.py" "$B" "$D/storage"
python "$S/difficulty_inventory.py" "$B" "$D/storage"
```

Files are exclusive. Use fresh output directories. With the original
retained B and D ledgers, `python "$S/difficulty_verify.py" "$D" "$B"`
checks the prior receipt hashes and recomputes ranking, confirmation
reports, family and shape tables and the decision. Fresh runs have
different timing hashes. Compare their identity sets and rates instead.
Rebuild the four screen files separately to reproduce the scores used by
the ranking. Local workers generated fresh inputs in parallel with
discovery. Only the four discovery panels entered ranking. Confirmation
metrics for the selected candidate were first computed after freezing it.

## What changes per family?

Use the previous [seven-family fallback](../robust/best.json) throughout.
Keep the slot schedule, task split, rows and context, filter and proposal
weights. Read digits in the order graph-augmented, additive, quadratic,
periodic, soft-routing, partition and factor. Each digit specifies one
intervention. These digits have a different meaning from the previous
round. Draw one fraction per table with a deterministic stream keyed by
36751 and upstream address.

* 0 retains the previous input and target.
* 1 draws a fraction uniformly between .02 and .28. For classification,
  replace each label with that probability by sampling from the empirical
  distribution of context labels before noise. The sampled class can
  equal the old one. For regression, add Gaussian noise with standard
  deviation twice that fraction times the context target standard deviation.
* 2 raises the fraction ceiling to .46. Outside graph and factor, expose
  only 1–4 random columns on 8% of tables, mask cells at a uniform rate
  between .002 and .09 on another 14%, or bin a subset of columns using
  context quantiles on another 10%. Retain the original targets through
  the feature changes. Losing signal is a measured risk of this policy.

Graph regression keeps the upstream target under all interventions.
No reference labels or predictions from a pretrained model are used.
All four discovery panels share raw tasks across recipes. The two
confirmations use disjoint upstream address ranges 51648–55247 and
55248–58847. Each range contains 1,200 anchor, 1,200 native comparison
and 1,200 candidate tasks. The width feasibility probe ends at 51647.

## Frozen comparison

Measure matched third-neighbor coverage on the eight feature descriptors
and separately on the four held-out synthetic probe improvements clipped
to [−1, 1]. Both use the same sampling scheme as the prior round. Compare
the accelerated implementation against the scalar feature score and
median behavior score at every 313th code plus the last one on each
discovery panel. Use permutations 366–385.

Rank 2,187 settings first by the largest deficit across classification ET
pass, raw weak share and delivered volume, with no reward for exceeding
these gates. Among ties maximize the worst median behavior coverage
over tasks and panels, subtracting twice the largest positive shortfall
of the lower-tenth feature score from .85 classification or .80 regression.
Break remaining ties by that coverage margin, then worst regression
behavior. The twofold penalty is an exploratory tradeoff.

Replace the incumbent only if the discovery winner passes primary
synthetic thresholds and lower tenths on **both** fresh panels, improves
classification behavior on both, and loses at most .02 regression
behavior on either. The extra conditions are conservative search rules.
Passing them would still leave real-data and resource qualification open.
No real descriptor or hit count is used to score or veto recipes.
