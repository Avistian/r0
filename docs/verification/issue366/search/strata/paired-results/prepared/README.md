# Revised split prepared delivery

**Source recovery PASS across 16,128 unique tasks.** All eight pairs reproduced
the original order across forced interruptions. Acknowledgements covered
6,612,480 query targets. Each pair used 585,930,165–594,800,028 logical
bytes and took 18.06–30.84 seconds to export with eight workers. Active
widths ranged from 2 to 96. There were 72 tasks below five features and
144 above 64. Learner recovery and GPU capacity remain unmeasured.

[Recipe](../recipe.json) · [Publication and replay receipts](receipts.csv) ·
[Compatible batch counts](batches.csv) · [A100 handoff](capacity.md)

## Reproduce from local synthetic records

Use the [paired comparison](../../paired.md) and [full source replay](../scaling/README.md).
The paired and regenerated delivery ledgers must match the pinned SHA-256
index. Each replay directory needs its native spool. The audit uses fresh
output directories and requires no new downloads.

```bash
set -eu
mkdir "$O/split-raw"
for j in {48..50}
do
  ln -s "$O/paired-scale12/$j-12" "$O/split-raw/$j"
done
for j in {51..63}
do
  ln -s "$O/paired-replay/$j" "$O/split-raw/$j"
done
for j in {48..62..2}
do
  out="$O/split-final-$j"
  python "$S/split_delivery.py" "$O" "$O/split-raw" "$out" --first "$j"
  sha=$(sha256sum "$out/ready/schedule.json" | cut -d' ' -f1)
  python "$S/numeric_restart.py" "$out" --split-sha "$sha"
done
python "$S/split_receipts.py" "$O" "$O/split-receipts"
```

The example trusts the schedule immediately after local publication.
For a separate reader use the corresponding schedule digest from the
[receipts](receipts.csv). The reader requires the ready directory, the
publication receipt and that digest. It does not open the search banks.
Every episode is checked against its size, hash, identity, context and
query length. The reader has no online generation fallback.

## What the interruption verifies

Each pair of inventories contains 2,016 distinct episodes. Start a baseline
reader with one worker, four batches prefetched and eight episodes per batch.
In a separate process, persist the cursor after 1,000 acknowledgements and
exit with status 73 after delivering another eight. Resume with two workers
and 16 prefetched batches. Compare the ordered IDs and 410 targets per task
for both paths against the original ledgers. Unacknowledged tasks must
reappear and acknowledged tasks must occur exactly once.

The 600 MiB publication limit covers logical bytes of ready payloads and
the schedule per pair. Reserve space separately for staging, raw spools,
logs and filesystem overhead. Export starts from previously generated
sources and includes target reconstruction, filtering, serialization and
readback. It excludes original draws and selection. No model or optimizer
runs during the source replay.
