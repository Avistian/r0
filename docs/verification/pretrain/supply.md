# CPU input path before a funded pilot

The dry-run planner can prove slot counts and memory estimates without
ever sampling a table. This second check actually generated, filtered,
staged, fingerprinted and prepared **13,600 distinct feature matrices**.
Training credit is zero. It covers the first A and B windows and the
first C window with 60k × 512 training slots in the 40M candidate.

| Phase | Accepted | Graph fits | Extra draws | Equal-weight | Refused | Workers | Seconds | Tables/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 10,000 | 7,579 | 1,771 | 650 | 19,983 | 7 | 733.54 | 13.63 |
| B | 2,400 | 2,400 | 0 | 0 | 7,301 | 6 | 372.92 | 6.44 |
| C | 1,200 | 1,200 | 0 | 0 | 3,097 | 6 | 579.69 | 2.07 |

A, B and C respectively delivered 96, 33 and 53 microbatches. C included
two 60,000 × 512 examples in one page. The A census includes 484 graphs
with four draws, 106 with three, 107 with two and 6,882 with one.
The sum across all stages is 11,179 graph fits + 1,771 additional draws
+ 650 Equal-weight tables. Refusals count attempts in the committed
search, excluding speculative work. [Raw summary](supply.json)

### How to interpret the time

The check ran in Linux on arm64 with 12 logical CPUs. Its case budget
was 10 cores, leaving three A or four B/C positions for support. The
consumer read pages as soon as the real delivery policy allowed. The
timing includes process startup and prefill, without GPU copies, an
optimizer or GPU synchronization. Other local verification ran on the
same host. These observations cannot establish production supply, input
wait, queue depth with a concurrent A100 or MFU. No linear extrapolation
of these clocks enters the budget model.

The first run produced its inputs with the committed generator and
planner. Timing and the exact speculative overflow assignments can change
with worker order. A replay check should verify stage counts, family
counts, draw limits, fingerprint uniqueness, shape boundaries and
refusal visibility. It should not expect an identical execution time.

### Reproduce

Use the [local preflight environment](runbook.md) and the existing,
verified upstream source. The program writes only an aggregate report to
the console. It reserves no accelerator. It needs enough space for the
rolling file-backed pages. Do not retain the generated tables for
training or count them as progress in a later campaign.

```bash
python docs/verification/pretrain/supply.py --tables 40000000 \
  --upstream "$prior" --cores 10
```

The check uses one corpus-wide set of SHA-256 values. A duplicate,
an exhausted grant ledger, an invalid numerical result, a timeout
or a missing delivery stops the check. The result reports the maximum
single worker RSS separately from the parent RSS. Shared pages make a
sum of all process RSS readings unsuitable for estimating container
memory.
