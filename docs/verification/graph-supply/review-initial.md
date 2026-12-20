# Initial independent review and follow-up

Two read-only reviews covered the 33 files in
`d2ff1d46fa5be0738264b208fcdbc0cdcc3fa328...ed9b259d8acda4cb943e7b8d884635a1ec7d03e7`.
The findings describe **that early diff**. Both reviews used static
inspection. The follow-up below records subsequent work separately.

## Standards

- **Private imports.** The [module entry-point rule](../../../src/r0/modules/README.md)
  also covers tests. At the reviewed revision, `equal.py`, `forest.py`,
  `parity.py`, `profile.py`, `source.py` and the forest tests reached into
  implementation modules such as `r0.modules.generation.lib.mixture_table`.
- **Global randomness.** The [coding standard](../../../CODING_STANDARDS.md)
  and module guide require explicit generators. The earlier adapter seeded
  global NumPy, Python and Torch state. Saving and restoring those states
  still left a rule violation. The old kernel profile also drew noise
  through implicit generators.
- **Build tools.** The reviewer asked whether the new temporary image's
  GCC, development headers and OpenMP runtime count as dependencies
  under [the repository rule](../../../AGENTS.md). There was explicit
  compute approval. There was no separate package approval.
- **Design concerns.** Repeated version and width checks in the recursive
  forest, duplicated distance instrumentation, repeated
  `x, y, levels, classes` arguments, abbreviated node bounds in C and
  several jobs in `modal_cpu.py` all deserved a second look.

### Follow-up

The scripts and tests now use the public module exports. The sampler
binds [request-local streams](../../../scripts/graph_supply/graph.py)
to the pinned generator modules. The kernel profile also uses explicit
generators. The [image builder](../../../scripts/graph_supply/modal_cpu.py)
names the system tools it installs in the disposable worker. A local
run needs a compatible C compiler. No packages were added to the
project dependency files.

The forest version and width policy are centralized. The distance
tests share instrumentation, the C bounds have descriptive names and
the CPU reservation ledger is separate from the launcher. Raw tables
and model-ready batches still have separate representations. Several
raw validation functions retain their array and schema arguments.

## Spec

- **P0.** The longer paired test shared graph construction and
  continuation logic between both implementations. A defect could pass
  the required KS, class and ExtraTrees checks on both sides.
- **P1.** The first full-width family census skipped production alias,
  class-support and packing checks.
- **P1.** One all-numeric binary seed per mechanism at longer heights
  was insufficient to characterize ExtraTrees acceptance.
- **P1.** A first wave of 40 tables from 63 producers at 60k let
  fast completions stand in for sustained supply. The initial benchmark
  also omitted exact quotas.
- **P1.** The measured mixture recorded routing scores while missing
  the History and Nine-wide changes to the responses. About 39% of
  Stage A slots were affected.

The reviewer found no material unrelated scope in that diff.

### Follow-up

The [independent traversal](../../../scripts/graph_supply/reference.py)
records fitted state from the original sampler (`c2d39247`). The
[family census](families.md) now uses the production admission and packing
function (`68e78541`). The [expanded panel](parity-checks.md) includes
50 seeds at each of five heights plus separate routed and variable tests.
History and Nine-wide now use their response transformations
(`817f6113`) and have paired checks (`806568e6`). The full inventory,
[longer CPU measurements](queues.md) and [live intervals](qualification.md)
make the earlier first-wave result unnecessary. The 30% end-to-end MFU
requirement remains open.

**Initial totals.** Standards had eight findings, including two hard violations
led by the private imports. Spec had five, led by the shared tall-table reference.
