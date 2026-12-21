# How to tell whether a synthetic continuation is fresh

**Decision.** Accept the full 10,000-source replacement. Two disjoint
1,024-row views from each give 20,000 examples for another 5,000
updates at four views per update. None of the 10,000 physical sources
belongs to the parent draw. All six continuations use this same
inventory. The two seeds choose the orders. Count an example only once
when reporting diversity.

## Why the first candidate failed

The [archive audit](extended/history.json) found 5,959 common episode
files by SHA-256. Comparing the physical source digests instead found
6,654. A change to a task, mask or representation can produce a new
file from a familiar source. Of the 695 extra matches, 246 remained
binary, 171 remained multiclass and 275 remained regression. Three
crossed between binary and multiclass. A new archive name would have
hidden the problem. Of the 10,000 selected replacements, 2,228 also
occur in that unused alternative archive. Freshness here means disjoint
from the sources actually used at 10k.

We recovered the first selection from its [original
inventory](../issue367/tabicl/scale_candidates.py), excluded its
sources, and kept the [same policy](extension-plan.md). The smaller
fallback with repeated windows would have lost too many useful
regression problems in the initial check. The archived regression
supplements supplied 2,249 eligible extra candidates. The selection
used 1,695 supplemental regression sources. No fallback was needed.

## Reproducibility and refusals

The [11 partition receipts](extended/draw-receipts.json) record 35,309
proposals across 3,008 requested binary slots. 3,005 passed and 32,304
were refused. Three slots exhausted 128 attempts. Acceptance was
8.51% **per proposal** and 99.90% **per requested slot**. The most
frequent refusals were minority frequency outside the allowed range
(9,913), an absent class in the context (7,799) and loss of width
(5,271). Nonfinite graphs accounted for 3,242. The [full
counts](extended/draw.json) include the less frequent reasons. Passing
a binary filter qualifies a candidate for selection. It does not
guarantee that it will train a model.

The [replay](extension_history.py) matched 16,522 earlier attempts
in 1,635 saved prefixes. It separately regenerated 83 requests from
four partitions and matched all 1,108 attempts, including the accepted
payload digests. We built a preliminary cache with the independently
replayed tail. Once every original job finished, a second build using
only original outputs reproduced the slot file, draw summary, manifest,
monitor files and 2,811,740,160 bytes of prepared ranks exactly. These
are two builds of the same population. No example gained extra weight.

## What stayed fixed and what changed

The [51 predeclared cells](../../../scripts/architecture35/draw.py)
retain 3,334 binary, 3,333 multiclass and 3,333 regression tasks.
There are 1,953 History, 1,952 Nine-wide, 1,946 Native, 3,500 Common
and 649 Equal-weight slots. Of the 2,950 Common binary slots, 1,680
come from the rare group. The same quota need not produce identical
features or difficulty.

| Property per 10,000 | Parent | Follow-up |
|---|---:|---:|
| At least one categorical feature | 7,197 | 6,686 |
| Missing values in support | 1,115 | 1,666 |
| At most four features | 409 | 677 |
| More than 64 features | 861 | 750 |
| Wide binary | 336 | 665 |
| Wide multiclass | 247 | 23 |
| Wide regression | 278 | 62 |
| Imbalanced binary | 1,717 | 1,729 |
| Useful to both binary probes | 2,926 | 2,767 |
| Useful to both multiclass probes | 3,316 | 3,180 |
| Useful to both regression probes | 3,305 | 3,227 |

Every [required floor](../issue367/tabicl/matched_coverage.py) passed.
The smaller changes in total width hide a shift toward wide binary
tasks. The new views had 2 to 192 features, with quartiles 8, 26 and
57. The 512-feature checks are separate engineering tests. The
comparison between architectures within each block remains paired.
The change between blocks also includes a different sample and
restarting the optimizer. It cannot isolate the effect of more steps.

## Duplicated tasks and duplicated rows answer different questions

The [content check](extension_cache.py) compared prepared tables by
three signatures. Even after discarding labels and the boundary
between context and query, sorting features within each row and
sorting the rows, all 60,000 training views were distinct. They were
disjoint from the 96 independent label checks and 256 fixed synthetic
problems. The selection excluded the 153,600 protected synthetic
source signatures.

Within the new problems, 83,431 of 5,120,000 query feature vectors
matched a labeled context vector (1.63%). No new view had every query
matched. The [parent measurement](overlap.md) was 1.76%. This is why
the evaluation also removes matched queries before checking whether
the predictor still uses labels. A hash cannot certify that different
generators learned different functions, or that a future 50-million
table campaign will be unique.

Use the [private replay instructions](extension-replay.md) to rebuild
and compare source content. The public receipts allow independent
accounting and integrity checks without exposing tables.
