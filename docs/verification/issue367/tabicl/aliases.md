# How many synthetic tables give away the target?

On 499 of 25,703 eligible training entries, one input column was enough
to recover the answer on every one of the first 32 query rows. These
are the queries used by the local training runs. An exact observable
relationship can come from a valid deterministic generator. This audit
cannot tell which variable caused the other.

[Context audit](aliases.json) · [Query replay](alias-queries.json) ·
[Replacement audit](replacements.json) · [Earlier input audit](observations.md)

## Two separate checks

First, [scan](check_aliases.py) the 3,072 labeled rows in each training
entry from blocks 86–93. Require complete observations in a single
feature. Count classification when the feature and target values map
one-to-one in both directions. Count regression when an affine map
between the feature and the target has maximum absolute residual at most
one millionth of the target range. The two target extrema fix the map.
Negative slopes qualify. Exact copies enter only the first column below.

| Training source | Entries | Copies | Other class recodes | Other affine recodes |
|---|---:|---:|---:|---:|
| Native | 5,718 | 3 | 115 | 63 |
| History | 7,997 | 1 | 58 | 56 |
| Nine-wide | 8,001 | 3 | 79 | 78 |
| Equal-weight | 3,987 | 0 | 0 | 43 |
| **Total** | **25,703** | **7** | **252** | **240** |

Next, [reconstruct the first matching relation](check_alias_queries.py)
from the context and apply it to the synthetic training queries. All
499 relations matched the first 32 labels. Over 1,024 labels per table,
496 matched completely. Three missed one row each. This second check
does not participate in scheduling. There was no nominal recode in
the screened pool, so the query replay needs only numeric columns.

There were 24,149 distinct labeled contexts, hashing task type, nominal
mask, decoded values including missingness, and targets in source order.
The 1,554 extra copies all had matching upstream source hashes. The
sampler already uses each upstream source at most once in a run. None
of the 1,152 distinct contexts from the existing validation stream
matched a training context. This detects identical rows in identical
order. It cannot exclude near duplicates.

## What changes during training?

Schedule v3 already rejects direct copies and constant regression
prefixes. The new opt-in `--schedule-version 4` additionally removes
the other recodes. The [screen](../../../../scripts/mixture367/context_screen.py)
sees the original labeled context only. It never uses the learner,
development scores or query labels to choose a replacement.

The [sampler](../../../../scripts/mixture367/mixture_schedule.py) starts
from the same shuffled v3 draw. It fills each affected position from
the other end of the source's queue, preferring sources unique to the
arm. Matching uses the actual number of output classes. Three upstream
adapters declare a capacity of ten even for binary episodes. Equal-weight
uses the declared vocabulary. A different class count defers a candidate
to its own queue. These deferrals are recorded at the position where
they occurred, separately from permanent exclusions. Long extensions
can reach a previously used replacement. The sampler records this and
fills that position again, preserving the prefix and source uniqueness.

Two earlier replay attempts failed. Matching the stored task type alone
changed 25 and 21 class counts, including 21 and 14 binary versus
multiclass switches. Matching active counts alone let a Nine-wide spare
displace a later History table from the same upstream source. Neither
draft was used for training.

The [final check](check_replacements.py) reconstructs all 7,168 views,
compares each changed slot with its predecessor, and checks that every
other slot is unchanged. No flagged table survives. Validation and the
reserved test schedule retain their original identities.

| Four-source training schedule | Seed 36701 | Seed 36702 |
|---|---:|---:|
| Tables | 3,584 | 3,584 |
| Replaced | 64 | 54 |
| Binary | 318 | 317 |
| Multiclass | 1,976 | 1,969 |
| Regression | 1,290 | 1,298 |
| More than 256 columns | 14 | 16 |
| Missing cells on at least one row | 16 | 15 |
| Original, any nominal features | 133 | 130 |
| Discrete, any nominal features | 1,663 | 1,652 |
| Discrete, unseen query level | 209 | 229 |

The optional `--observation discrete-v1` changes only the representation
of selected numeric features. A column must have 2–16 distinct observed
values and at least four observations per distinct value on average in
the current training context. Random tokens preserve equality within
that context. Unseen values share a new token. This loses the original
ordering, which can matter for counts. Context labels, query targets,
row order, missingness and the number of columns stay fixed.

There are still very few missing cells and no training feature with
more than 256 observed levels in these views. This policy alone cannot
supply high-cardinality or missing-data expertise.

## Replay

Set `S1`, `DOC` and `PYTHONPATH` as in the [replay guide](replay.md).
Use a private working directory `ROOT` containing the four v3 schedules
`support-{a,b}` and `support1536-{a,b}`. The final two scripts need the
schedules only. All three commands refuse to overwrite reports.

```bash
python "$DOC/check_aliases.py" --pool "$S1" --out "$ROOT"
python "$DOC/check_alias_queries.py" --pool "$S1" --root "$ROOT"
python "$DOC/check_replacements.py" --pool "$S1" --root "$ROOT"
```
