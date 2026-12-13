# #367 Step 0b · CPU generator admission

**HOLD. At 25,000 × 512 both profiles admitted 0/48 families and
0/5 groups.** D8 requires at least 20 families and all five groups.
Every one of the 384 catalog requests at 512 features returned
`ValueError: invalid sizes, active-feature count or split identity`.
The [G7 audit](G7.md) traces this to the shared 256-feature task
contract and explains why each guard stays in place. The learner's
width setting is independent of generator admission.

## Six-size census

Measured on Linux CPU against r0 `1a5aa5d610fb98cfc71db47b835ef5b838df948f`.
Each size links to a paired CSV with family, status, active columns,
seconds per table, wall seconds per attempt, peak RSS in bytes and exact
error text for each profile. Missing table time means no table completed.

| Rows × features | Default admitted / 48 | Production admitted / 48 | Groups default / production |
| --- | ---: | ---: | ---: |
| [4,096 × 256](results/4096x256.csv) | 11 | 36 | 2 / 5 |
| [4,096 × 512](results/4096x512.csv) | 0 | 0 | 0 / 0 |
| [10,240 × 512](results/10240x512.csv) | 0 | 0 | 0 / 0 |
| [25,000 × 512](results/25000x512.csv) | 0 | 0 | 0 / 0 |
| [60,000 × 256](results/60000x256.csv) | 0 | 12 | 0 / 3 |
| [60,000 × 512](results/60000x512.csv) | 0 | 0 | 0 / 0 |

Of 576 catalog attempts, 59 produced exact, training-eligible tables,
516 refused and one timed out. At 60,000 × 256 under production,
`analytic/composition` hit the 120-second deadline. The 12 successful
families were seven analytic, three causal and two tree. The other
35 refused. The existing production profile raises resource budgets
and changes some sampling laws and the large-row task version.
Read [the comparison settings](run.md) before attributing gains to memory.

## How the five arms map to the measurements

- **Equal-weight control** uses the 48 catalog families. For the
  [five-group totals](results/summary.csv), count 10 analytic, 3 causal,
  16 graph, 9 network and 10 tree families. The tree group combines
  six `tree/` and four `fitted-tree/` entries. The CSVs keep every ID.
- **Native** uses the pinned upstream graph. **History, Revised split
  and Nine-wide** share the seven response functions measured with that
  graph. These are graph-augmented, additive, quadratic, periodic,
  soft-routing, partition and factor. Each base probe regenerates the
  same seeded source for its size. These probes test the shared parts
  before arm-specific selection and replay.
- **Component** runs each response with full-width synthetic inputs.
  All 84 calls completed. At 25,000 × 512 this isolates a working
  response calculation from a native draw with 511 active columns.
  These calls contribute zero catalog or native admissions.

The native and component paths have no equivalent production switch.
Their default and production columns use 2 and 4 GiB process RSS stops,
respectively. `NARROW` means the generator completed below the requested
width. Only exact shapes qualify. Each column covers native plus seven
responses at one source address.

| Requested | Active in both profiles | Exact default / 8 | Exact raised / 8 |
| --- | ---: | ---: | ---: |
| 4,096 × 256 | 255 | 0 | 0 |
| 4,096 × 512 | 501 | 0 | 0 |
| 10,240 × 512 | 498 | 0 | 0 |
| 25,000 × 512 | 511 | 0 | 0 |
| 60,000 × 256 | 256 | 8 | 8 |
| 60,000 × 512 | 510 | 0 | 0 |

All 96 base calls completed. The 16 source hashes within each size
matched, so the eight rows per profile share a draw. These observations
cannot establish an admission probability, sustained throughput,
learner quality or a complete training schedule. GPU throughput and
memory are **NOT MEASURED**.

## Review and replay

[Raw worker results](results/raw) retain all 756 observations.
[Replay instructions](run.md) cover checksum verification, regeneration
of the paired CSVs and a fresh offline run. [Additional guard checks](guards)
isolate the 20,000-row boundary from the 256-feature limit. No family
was replaced and no prior, limit or training behavior changed.
