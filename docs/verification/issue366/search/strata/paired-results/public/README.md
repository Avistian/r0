# Public revised split inventory

> [Opt-in wide reservation and fresh supply checks](feasible/README.md) preserve the original refusal and all frozen ledger identities.
> [Four independent supply blocks](supply/README.md) filled both pairs. The earlier refusal remains part of the evidence.

Use `TrainingMixture()` for the
[paired candidate](../README.md). The explicit core for this profile
is the pinned upstream graph generator. It supplies every feature array.
The original response survives on 504 of 1,008 deliveries. Another 96
augment it and 408 use six alternative response functions. These are
response mechanisms on common upstream inputs.

Reconstructed I2 remains a separate profile and missed its own speed
target (4.243 seconds versus 0.75 seconds). Changing the feature source
would require new validation. This is the default for mixture preparation
only. The learner, hosted jobs and legacy family configurations are unchanged.

## Verified results

[Paired blocks 48–63](paired.csv) reproduced all 16 delivery ledgers byte
for byte. The 19,200 proposal addresses, upstream content digests and
observed identities were distinct. The gate accepted 19,126 proposals.
The selector delivered 16,128 tables, including 10,464 classification
and 5,664 regression tables. 144 exceeded 64 active columns and 72 had
fewer than five. The ledger hashes include all rejections and the
membership of every delivered proposal.

[Fresh block 64](source64.json) produced 1,200 inputs but the selector
[refused the block](refusal64.json). Its context gate accepted 1,187.
Of the 240 native regression responses required, only one came from
the reserved slots. The ordinary pool had 238 eligible native regression
responses for the 239 left to fill. The remaining roles had enough
candidates. Zero tables were delivered. The refusal counts come from
observing the role capacities and eligibility during a separate diagnostic
replay on the same saved arrays. The role order in the receipt is native,
graph-augmented and other. The ledger column for delivered was set to
zero for every row after refusal.

[Fresh block 65](source65.json) was a second supply diagnostic.
It produced 1,200 inputs, accepted 1,194 and [selected 1,008](delivered65.csv).
The 654 classification and 354 regression deliveries included nine
tables above 64 active columns and five below five active columns.
Across the 16 paired and two fresh blocks, all 21,600 raw input digests
and addresses were distinct.

**One of two fresh blocks filled.** Although the gate accepted 2,381
of 2,400 proposals, the fixed role quotas allowed only 1,008 of the
planned 2,016 selections. No complete fresh pair was available. There
was no redraw, quota relaxation or automatic replacement. Two blocks
do not establish a long-run fill rate. Sustained supply needs a separate
decision and validation before production use.

## Call the inventory interface

The existing single-address API cannot choose the context-dependent
routing and fixed quotas of this profile. Supply one complete inventory.

```python
from pathlib import Path
from r0.modules.generation import TrainingMixture

plan = TrainingMixture()
requests = plan.inventory_requests(66)
bank = {request.address: read_upstream(request) for request in requests}
inventory = plan.ranked_inventory(
    66, bank, library=Path("r0-366-split-library-b65bf74b.bin"), workers=2
)
episodes = (draw.table.episode() for draw in inventory.delivered)
```

Here `read_upstream` is the caller's verified synthetic reader. See
[the runnable example](../../../../../../../scripts/mixture366/verify_split_profile.py)
for one implementation. The caller must bind the local upstream archive,
request seed, task, width and raw content to each address. No upstream
code is bundled. Use only synthetic inputs. An array alone cannot prove
its provenance.

- Each `SplitRequest` declares the pinned revision and archive SHA-256,
  seed, classification flag, requested width and source address. Use
  1,024 rows, context 614 and up to ten classes. Raw features are finite
  float32 arrays and targets are one-dimensional int64 class labels or
  float32 regression values. Active width is measured on the supplied
  array. Wide requests use 96, 192, 384 and 512 columns. No padding or
  truncation to the previous 64-column ceiling occurs.
- The paired recipe retains upstream columns in their numeric encoding.
  Ranking measures the share of columns with at most ten distinct finite
  context values as a proxy for categorical features. It does not infer a
  vocabulary or relabel those columns in the episode. Masked cells become
  missing values. Class labels use a ten-class vocabulary even for
  proposals that only use two labels.
- The profile takes a private snapshot, verifies source uniqueness and
  checks for overlap with the ranking library. It scores 1,152 ordinary
  proposals using only the first 614 rows, with 410 for fitting. The
  remaining slots contain 24 wide and 24 shaped proposals. Context-only
  ExtraTrees eligibility precedes ranking. No learner or query scores
  choose the response allocation. The fixed quotas require 654
  classification and 354 regression deliveries. Insufficient eligible
  tasks raise an error without a redraw.
- `inventory.draws` and `inventory.source_hashes` follow request order.
  Each draw carries an address, family, operation and observed table.
  `table.accepted` records filtering. Membership in
  `inventory.delivered_addresses` records final selection.
  `inventory.delivered` returns the selected draws in ascending address
  order. The original delivery CSV marks membership in request order.
  Preserve the intended ordering explicitly when binding a reader.
  See [Prepare a pair](prepare.md) for the prepared delivery workflow.
- Blocks 48–63 replay the frozen inventory addresses. Block 64 starts
  the new disjoint address ranges at 3,600,000. Each new block reserves
  7,200 addresses. The upper bound protects the upstream 32-bit seed.
  Fresh blocks are separate experiments. They do not inherit the
  historical coverage results.

## Synthetic ranking library

The [recipe digest](../recipe.json) is `plan.identity`. The library is
independently pinned by `plan.ranking_library_sha256`.

| Artifact | SHA-256 |
| --- | --- |
| Recipe | `e1feb6564b924bcb94a39b8fa75eb656c872f22059505921deffab4a2fcb8d3f` |
| Library | `b65bf74b2c704c574e43f6454318f599f00093cddc7690cc26e5c69b7dfabfd4` |

The operator copy is `r0-366-split-library-b65bf74b.bin` in Downloads.
The 5,249,856-byte binary stays outside Git. It contains 67,200 source
digests and 112 task-specific matrices of accepted synthetic context
descriptors across 56 panels. It contains no real tables or raw targets.
A fresh export verifies the locked history while allowing profiling data
to vary. It excludes only `seconds`, `postprocess_s`, `rss_kib` and
`audit_rss_kib` from the row digest. It verifies all other fields in
ledger order and checks the final binary digest before writing.

## Reproduce

Use the local paths from the [paired replay](../../paired.md) and
[raw spools](../scaling/README.md). Set `S=scripts/mixture366`,
`O` to the paired bank root, `W` to the numeric bank root and
`UPSTREAM` to the extracted pinned checkout with the archive alongside
it. Set `RAW` to a directory with `48/native` through `63/native`.
For the earlier scaling replay use the corresponding 12-worker results
for blocks 48–50. The other blocks come from paired-replay. Provide
fresh destinations. The export can be skipped when using the verified
operator copy directly as `LIB`.

```bash
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
LIB="$O/split-library.bin"
python "$S/export_split_library.py" "$O" "$W" "$LIB"
python "$S/verify_split_profile.py" "$RAW" "$LIB" "$O/public-final" --workers 6
```

Run the following two diagnostics independently. The first is expected
to exit with `insufficient accepted proposals for revised-split quotas`.
Record both results even when a block cannot be filled.

```bash
python "$S/verify_split_profile.py" "$O/public-fresh-raw" "$LIB" "$O/public-fresh" --fresh-source "$UPSTREAM" --fresh-block 64 --workers 2
```

```bash
python "$S/verify_split_profile.py" "$O/public-fresh-raw" "$LIB" "$O/public-fresh65" --fresh-source "$UPSTREAM" --fresh-block 65 --workers 2
```

The fresh-source command uses a Linux process pool and the existing
pinned archive. It needs no prior raw inventory. Each command retains
all 1,200 decisions per successful block. On refusal the fresh command
retains the source files and their aggregate receipt and stops before
writing a delivery ledger. The paired verifier checks the byte hash
of each reconstructed decision ledger against the earlier verified
digest. The timing in the summary covers the public call from in-memory
arrays through ranking. Input generation, loading and subsequent
episode conversion are separate costs. Local runs shared CPU resources.
