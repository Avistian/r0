# Resume the revised split with the public delivery reader

The eight [recovery records](recovery.csv) reproduce the proposal-ledger
order of all 16,128 selected synthetic tasks. Each row covers two inventories
and 826,560 acknowledged query targets. The sequence digest covers the JSON
array of episode IDs in order, using Python's default separators.

Use the frozen ready directories and receipts from [PR #383](https://github.com/Avistian/r0/pull/383).
In a checkout containing the public reader, run from the repository root
with the project environment and a fresh output directory.

```bash
python scripts/mixture366/public_recovery.py "$O" "$O/split-receipts/receipts.csv" "$O/public-review"
diff "$O/public-review/recovery.csv" docs/verification/issue366/search/strata/paired-results/public-delivery/recovery.csv
```

The reader requires the trusted schedule digest and recipe digest. It
checks all payloads before admitting a pair and checks each again on read.
The 600 MiB limit covers one ready directory. Keep consumption logs outside
it. This replay saves the cursor at 1,000 acknowledged tasks with eight
more pending, closes the reader, and restores with two workers instead
of one. It verifies all eight pending tasks reappear in order.

For a separate CPU trainer checkpoint test, run
`pytest tests/delivery/test_prepared_mixture.py`. That tiny synthetic
fixture updates the model across a restart. The full sequence replay
measures delivery only. GPU throughput and learner quality remain open.

The separate public inventory adapter regenerated pair 48–49 from
2,400 raw proposals. Its schedule SHA-256 was
`9e4853b99be20a693e27deea2315871ad0c06bbb3dbe40a8ce56bba8b447e7ae`.
Reopening those newly written payloads reproduced the complete first
row of recovery.csv, including the sequence digest after restart.
