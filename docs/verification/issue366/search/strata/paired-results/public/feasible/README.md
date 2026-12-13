# A feasible wide reservation for the two supply diagnostics

**Offline supply result only.** Keep the [original refusal](../refusal64.json).
The opt-in rule was designed after observing block 64. Its success on
these inputs is a regression check. Estimating reliability needs new
independent blocks and a prespecified failure policy.

The original selector preferred widths through 128, then smaller addresses,
and committed the first three eligible wide regression tasks before checking
the remaining response quotas. It took one native and two alternatives.
That left a demand for 239 ordinary native regressions with only 238
eligible. The additional accepted native at address 3600021 has 190 active
features. Including it fills the exact quota from the original proposals.

Use `TrainingMixture("revised-split", core="official", feasible_wide=True)`
to try the wide combinations in the same preference order, within the
256-feature A100 envelope. Take the first combination that can fill
every remaining response count. Keep the narrow, masked and tail choices
fixed. Each feasible combination leaves at most the accepted count in
each disjoint ordinary role, so greedy ranking can fill the quotas.
If no combination works, refuse the block. The ordinary ranking, quality
thresholds and 1,200 requests are unchanged. No new draws, replacement
targets, or cross-block borrowing occur.

The identity is SHA-256 of the UTF-8 string consisting of the original
recipe digest followed by `:first-feasible-wide-v1`. The unmodified public
call continues to use the original recipe and still refuses block 64.
A reference learner capped at 128 features cannot consume this pair.
Never truncate the 190-column task or drop it from the denominator.

## Prepared delivery

The [publication receipt](published.json) covers all 2,016 tasks from
blocks 64–65. It includes a 600 MiB logical cap. The [reader check](recovery.json)
reopened the pair using [#389](https://github.com/Avistian/r0/pull/389),
saved after 1,000 acknowledgements with eight pending and resumed with
two workers. The sequence hash covers the JSON list of all IDs in ledger
order. CPU input packing succeeded for every episode with the dimensions
from [#383](https://github.com/Avistian/r0/pull/383). No GPU or learner
comparison ran. Exactly one episode exceeded 128 columns.

## Reproduce from retained synthetic sources

Follow the [public profile](../README.md) for the frozen inputs. Use new
output locations. Set FRESH to the parent of directories 64 and 65.
The refusal ledger is in the public review archive as
`ledgers/refused-64.csv`. The supply comparison uses the full set of
32 historical extension references, reusing each reference's matched
sample size and all 20 seeds. It gives descriptive sensitivity on the
same two blocks. These comparisons are dependent.

```bash
python "$S/check_wide_feasibility.py" "$FRESH" "$LIB" "$REFUSED" "$O/verified-feasible64.csv"
python "$S/verify_split_profile.py" "$RAW" "$LIB" "$O/feasible-all" --workers 6 --feasible-wide
python "$S/prepare_public.py" "$FRESH" "$LIB" "$O/feasible-pair" --first 64 --workers 3 --feasible-wide
python "$S/feasible_audit.py" "$O" "$FRESH" "$LIB" "$O/feasible-audit" --workers 2
```

## Quality of the same two inventories

Keep the [per-block quality counts](quality.csv) separate from the
original paired screen. Both met the classification filter and weak-label
targets across all 824 classification proposals. The two inventories
delivered only three hard regressions in 708 regression slots. Crossing
each block with all 32 earlier references produced 59 passes in 64
comparisons. **HOLD for uniform coverage.**

| Block | Classification pass | Weak | Support passes | Where support failed |
| --- | ---: | ---: | ---: | --- |
| [64](support-64.csv) | 822/824 | 4/824 | 31/32 | Regression q10 79.81% on 38460 |
| [65](support-65.csv) | 821/824 | 2/824 | 28/32 | Classification on 38160, 38190, 38220 and 38360 |

The opt-in selector left block 65's decision ledger byte-identical.
Its four coverage misses therefore also apply to the frozen rule.
The negative fixture in `check_wide_feasibility.py` makes the second
native wide regression constant on an in-memory copy. The opt-in rule
still refused that impossible inventory. The original arrays remain
unchanged. No test references or query labels entered selection.

[Replaying all 16 historical blocks](paired.csv) produced identical
proposal and delivery ledgers for each, including all 16,128 selected
IDs. The new recipe digest changes the prepared schedule identity.
Do not resume an older checkpoint with the new recipe.

## What changes when the pairings change?

The original 32 paired comparisons are one pairing of 16 inventories
and 32 references. Cross every historical inventory with each reference.
Use each reference's original matched sample size, the original 20
subsamples and both coverage floors on the point estimate and q10.
The direct recount reproduces every original paired hit count. All
32 paired results still pass for both recipes.

| Frozen rule | All passes | Classification misses | Regression misses | Minimum classification / q10 | Minimum regression / q10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Revised split | 493/512 | 17 | 2 | 83.76% / 82.94% | 78.88% / 79.90% |
| Nine-wide | 496/512 | 16 | 0 | 83.52% / 82.98% | 80.57% / 80.19% |

The [crossed results](cross/summary.csv) include the original pairings.
Each [block file](cross/) gives the individual point and q10 results.
The two policies failed together on 13 pairings. Nine-wide passed six
that the revised split missed, and the reverse held three times.
Do not interpret the 512 pairings as independent experiments. Neither
rule guarantees the coverage floor on every pairing. Keep both for
learner comparison and retain the original primary designation.

Reproduce with the retained banks using
`python "$S/paired_cross_support.py" "$O" "$O/cross-support"`.
