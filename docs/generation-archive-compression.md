# Lossless task archive compression

New `save_group` calls use ZIP DEFLATE at level 1. Pass `compression="stored"`
to the Python API for the earlier uncompressed container. The generation runner
uses the default. Both containers retain the same four members per task, learner
versus privileged separation, numeric dtypes, full construction records and task
identities. No source family, quota, field or precision is removed.

Existing stored archives remain readable and keep their original checksums.
Receipts describe actual archive bytes; task content signatures describe decoded
content. Compression changes the receipt checksum, not the dataset identity.
No existing archive is rewritten on resume. The notebook's older source pin
continues to use its original writer until explicitly upgraded in a new campaign.

## Admission and recovery

The writer measures each member's level-1 raw-DEFLATE size before writing it,
then reserves conservative ZIP/ZIP64 headers and the accumulated central directory.
The actual ZIP write compresses the member again using the same encoder settings.
This deliberately spends extra compression CPU time so a byte-limit rejection
cannot write beyond the declared archive bound. It holds one member and its
compression buffer, not the entire shard. `max_bytes` is an archive storage
bound, not a memory limit or a bound on decompressed data.

A failed or interrupted group still has no completion receipt. Successful groups
retain SHA-256, member CRC verification, write-once publication and fsync behavior.
The local loader already supports both standard ZIP encodings. These archives
are locally produced output, not an arbitrary-upload processing interface.

## Measurements

The existing 392-task V4 pilot contains 234,312,816 uncompressed member bytes.
Of these, 202,432,982 are construction/provenance `card.json` records. Encoding
all members with raw DEFLATE level 1 produced 105,646,740 bytes; level 6 produced
97,853,970 bytes. These exclude ZIP headers and receipts. Every compressed member
was decompressed and compared byte-for-byte with its original.

Measured encoding time was approximately 2.61 seconds for level 1 versus 11.61
seconds for level 6, locally with another full-check process active. These are
member-only encoding measurements, not end-to-end generation speedups or a Colab
benchmark. They support choosing the fast level for the initial storage change.
The production writer performs the preflight compression in addition to encoding
for the actual ZIP write.

All 196 archives (392 tasks) were then rewritten through `save_group` and
reopened through `load_group`. Every member matched its original bytes and every
loaded content signature matched. Stored archive bytes fell from 234,483,240 to
105,817,164, about a 55% reduction. The instrumented read/write/comparison run
took 50.02 seconds; it did not regenerate tasks. Its profile attributes substantial
time to JSON encoding/decoding and fsync as well as compression. No generation
speedup follows from this isolated measurement.

The archive-level replay audit and profiling output are retained under ignored
`docs/evidence/issue-30-archive-compression/`. The original uncompressed pilot
and its [100M sensitivity calculation](generation-scale-measurements.md) remain
historical evidence. Do not simply apply an unweighted compression ratio to the
100M mixture: the family weights and per-cell costs differ. Throughput, larger
shards and full-scale storage remain unqualified.
