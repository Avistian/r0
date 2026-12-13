# Historical open-data leaders for #367

Keep six exploratory policies. Each is undominated across the seven
[catalog measures](scores.csv), either overall or within the 1,200-draw
budget. The historical comparison uses blocks 32–47. Compare these arms
on the same blocks. A comparison with the revised split on blocks 48–63
requires a new matched experiment. Never combine these panels into a
single ranking. All six retain their original [HOLD decisions](../decisions.csv).

| Policy | Draws | Distinctive coverage on 32 references | Original failures |
| --- | ---: | --- | --- |
| Dense | 2,400 | OpenML classification 299.80/394, CC18 55.80/72, BeyondArena classification 45.48/98 | synthetic, volume, regression |
| Strata | 2,400 | OpenML regression 93.63/103, TabArena regression 11.99/13, BeyondArena regression 23.99/44 | synthetic, volume, regression |
| History | 2,400 | TabArena classification 33.97/38 | volume, regression |
| Route | 1,200 | budget leader on both OpenML groups | synthetic, regression |
| Concentrated | 1,200 | budget leader on TabArena classification | synthetic |
| Exposure | 1,200 | trades CC18 for TabArena classification versus Route | incomplete, synthetic, regression, real |

Values are means of metadata support counts. Datasets overlap and the
same synthetic IDs may occur under different policies. Keep learner
budgets equal and report proposal costs separately. Do not select a
training default on benchmark membership or treat these results as
evidence of learner performance.

## Restore an exploratory pair

Use the retained all-widths archive and synthetic source banks from the
[confirmation](../README.md). The [policies](arms.json) pin the archive
digest and all original decisions. Each of the 96 [ledger records](ledgers.csv)
pins a complete proposal ledger and its ordered list of 1,008 delivered
IDs. Prepare into new directories with the project environment.

```bash
python "$S/open_reserve.py" "$O" "$O/reserve"
python "$S/open_transport.py" "$O" "$W" "$O/reserve" "$O/exploratory" --first 32
```

The pair contains 2,016 tasks per arm. Publication verifies raw hashes,
reconstructed responses, accepted identities, compact payload readback
and ordering. Allow up to 1 GiB per ready directory, plus staging,
source banks and logs. A learner must check the schedule and recipe
digests from a trusted copy of the [receipts](receipts.csv). The receipt
recipe digest covers the complete arm record in arms.json, serialized as
sorted-key JSON with Python default separators. The historical raw banks
remain necessary for reconstruction. The ledger archive alone cannot
regenerate the features.

All six first pairs reopened through the public prepared reader in
local integration testing. Each yielded all 2,016 IDs in ledger order
with 614 context and 410 query rows per episode. These acknowledgements
verify transport. No optimizer consumed these arms.

The portable policy and ledger archive is
`r0-366-open-leaders-89aa9ab7.zip`, SHA-256
`89aa9ab7b0b1cf1dfddfd53f05bed1b496f347c8ce8ab068a1dac58802ce4a92`.
It excludes source arrays and learner outputs.

## Reopen History on the paired extension

Use the separate extension ledger archive for blocks 48–63, with its own
arms.json and ledgers.csv. Pass the extracted directory as the preserved
argument to open_transport.py and set `--first 48`. These blocks have
ordinary addresses above the shape bank. Resolve only the 120 addresses
assigned to each supplemental bank for the requested block. All older
block pairs retain their original ordering.

The first History extension pair produced 2,016 tasks occupying
754,968,445 bytes with schedule SHA-256
`7845d0e8890962a1511944db52593037d4000ef448588b994a194d428a7a7069`.
Thirty tasks exceed 256 active columns. The exact History comparison
requires a learner supporting up to 512 columns.
