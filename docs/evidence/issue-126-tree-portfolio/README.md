# Tree portfolio: compiled snapshots and retained source topology

Source: `feat/explorer-tree-portfolio-labels`, based on PR313 (`085a1a34`).
The audit and browser loaded this isolated checkout; integration was untouched.

## Observed dispositions

The [final index](final/index.json) and [per-case table](dispositions.md) cover all
32 original tree/forest presets plus the new receipt-backed soft preset. The
coverage mixture is expanded using the actual scheduler's first position for
each stratum: MLP at 0, batch-refit forest at 3, independent forest at 4, and
support-only forest at 5. This yields 36 generated cases, not a claim that one
position covers a mixture or that every task address was checked.

- All 36 generate successfully under 60-second / 256MiB output bounds.
- 33 cases have retained source-tree inspection and actual component-response
  samples. Every enumerated component was sampled at row0 on input axis0, three
  base points in a narrow interval around its baseline; exact boundary probes
  are added by the existing evaluator. This is bounded availability evidence,
  not all-axis, all-address, performance or training-benefit qualification.
- Two historical standalone-network snapshots correctly lack source topology:
  `soft-oblique-tree-cpu` and `sampled-tree-extension-cpu`. Their actual compiled
  mechanism, generation graph and exact curve actions succeed. Their source-tree
  responses remain unavailable; no topology is inferred from weights.
- The coverage mixture's MLP stratum has no retained tree and correctly reports
  tree/response unavailability. Its forest strata are checked separately.

Inspection explicitly uses nodes=4096, working_bytes=1073741824, and default
channel/parameter caps. Generation uses each original request, with source seed
0 explicitly overriding configured seeds; coverage records retain effective
plan identity, scheduler position, original source task address and prefix.
These are chosen audit caps, not UI defaults or automatic budget escalation.

## Fix exposed by the audit

The initial [before index](before/index.json), eight failed case records and
`before.log` are retained. Larger caller limits incorrectly changed the ensemble
reconstruction's embedded limits, causing a false receipt-identity mismatch.
`cap-red.log` reproduces it through the public session. Reconstruction now admits
the archived recipe under caller caps and uses its retained limits for identity;
`cap-green.log` proves identical default/larger-cap diagnostics and tiny-cap
refusal. The final sweep has no refused stages. Prior failures remain evidence,
not silently overwritten results.

## Presentation and verification

Historical request keys, request bytes and replay behavior stay intact. Catalog
labels and notes distinguish compiled snapshots from source receipts. The new
`receipt-backed-soft-tree-cpu` uses the existing tree-extension constructor with
`families=["soft"]`; it is a new sample, not a reconstruction of an old dataset.
The [guide](../../explorer-guide.md) explains the distinction and existing controls.

`tests.log` records five catalog/request tests passing; `cap-green.log` records
three focused presentation/receipt/cap tests passing. Only the cheap catalog
assertion enters the default fast manifest. `final-tests.log` records all six
focused catalog/request/presentation cases passing on the final source. Browser results and screenshots show
both historical snapshots retaining compiled graph/curve functionality and the
new choice exposing real soft gates and probability-mass paths. Actual curve
JSON downloads and unchanged episode identities were checked, with zero JS
exceptions. Screenshots were visually inspected.

Run the audit from the repository root with its existing environment:

```bash
python3 scripts/run_check.py python scripts/audit_explorer_tree_portfolio.py \
  --out /tmp/r0-tree-portfolio-check
```

Full integrated `make check` remains the parent workflow's pending gate. Training
and evaluation smoke commands are not implemented on this base. This audit does
not mark all of T29 or #126 complete.
