# Construction catalog and browser portfolio qualification

Status: COMPLETE dispositions for all 684 currently offered construction presets.
656 generated and inspected; 28 declared scalar-cap refusals remain distinct.
Mechanism editing passed for 638 cases; 18 GP-column cases explicitly do not
support causal editing. Six historical invalid entries were replaced by three
supported descendant-fit entries. Hosted qualification remains `NOT_RUN`.
The successful explicit-cap counterfactual is separate from these 684 cases.
See `index.json` for stage counts and source identities, `cases-*.json` for every
case disposition, and [topology counts](topologies.md). This is bounded local
source/mechanism coverage; broader evidence boundaries below still apply.

## Source custody

Each case retains its actual audit source (`b0a861e9` or `86279249`), not the
later integrated source. A read-only [catalog comparison](catalog-equivalence.json)
confirms all 684 names and both exact raw/canonical controls hashes match qualified
source `7b178564`, read at `c6a21e8a` with no `src/` differences. Catalog equivalence is
not a claim that all 684 were rerun on 7b. Later fitted/nested workflows have their
own [exact-source qualification](https://github.com/Avistian/r0/blob/80b0f6ef/docs/evidence/issue-126-fitted-chain-ui/integrated/README.md).
The final report hashes retained ZIP and graph/editor artifacts; full per-case
artifacts remain at their recorded local packet paths. Reproduction controllers
are included, rather than committing hundreds of generated archives.

## What the two forms of evidence establish

The headless run enumerates the public `construction_examples` catalog and uses
`ExplorerSession` to construct and save each offered request, inspect its original
rows 0 and 3, and open the available mechanism editor. One construction seed and one
query identity per request is a bounded compatibility check, not a distributional,
all-seed, paper-faithfulness or downstream-learning qualification. GP-column
processes support the graph but explicitly do not support causal mechanism editing.

The separate visible browser portfolio uses actual pointer and keyboard input.
Four additional meaningful routes on source
`15c883059e74d7739cd1686e2fa98d8408a809a8` pass:

| Route | Actual workflow |
| --- | --- |
| Heterogeneous source root with independent standardization | Main picker, calibration rows 32, generate, graph, network editor, download, open, exact replay; Next retains frozen root |
| Batch-reference prototype root | Main picker, explicit batch lifecycle, generate, graph, network editor, download, open, exact replay; Next reconstructs population |
| Noisy gated network | Main picker, generate, graph with 98 steps, network editor, download, open, exact replay |
| Neural multiclass per-column GP process | Main picker, generate, nine-step original-row graph, download, open, exact replay; causal editor unavailable as designed |

See `browser/results.json` and the two published screenshots. The complete
original screenshot set remains at the paths and hashes in
`browser/screenshot-manifest.json`; oversized captures are not committed. The initial browser script
incorrectly tried the editor button from How it works; its retained failure is a
script navigation error. The corrected walkthrough selects Edit & compare. No
JavaScript exceptions were observed. Run the public server from the desired
checkout and `scripts/source_process_portfolio_browser.mjs CDP_PORT HTTP_URL OUT`. Set
`R0_EXPLORER_SOURCE` to the verified server checkout commit when recording a new
run; otherwise its source field is explicitly `NOT_RECORDED`.
These four routes supplement the earlier 30 constructor-settings, 34 observation,
and tree/GP/row/policy browser workflows. They do not mean every catalog entry was
browser tested. Browser source differs from the frozen headless audit source.

## Declared scalar boundaries are not successful generations

At construction seed 17, the P1 individual-width law draws hidden widths `[8, 126, 144]`.
Its unchanged source preset caps widths at 32, so the first violation is 126.
A separate cap 128 counterfactual still rejects 144. An explicitly recorded second
audit seed 0 also rejects an integer width 35 at the original cap 32. No clipping,
production reseeding or retry loop was introduced.

The controller initially stopped at case 467. The final segment recognizes only
the two exact hidden-width/hidden-count operational guards and requires matching
integer-valued scalar replay plus raw draw evidence before assigning
`DECLARED_OPERATIONAL_REJECTION`. Such cases do not have successful graph or
mechanism inspection; those stages are `NOT_RUN_AFTER_REJECTION`. Every other
unexpected failure still stops the audit. Prior failure packets remain intact. Counts are across declared preset cases
at one shared audit seed, not estimates of a prior rejection probability or training
mixture consumption.

The separate cap 256 example is outside the 684-case catalog count. It retains
the same seed and scalar laws and successfully generates widths `[8, 126, 144, 1]`, then passes graph and mechanism inspection. Its
[valid RunRequest](boundaries/cap256-run-request.json) preserves the 30-second wall
timeout and 64 MiB **archive-storage** bound. The 16 GiB caller/raw admission ceiling
is a conservative declared ceiling, not a memory limit or measured allocation.
The [worker receipt](boundaries/cap256-resources.json) reports 3.8933 seconds elapsed,
0.7882 seconds generation, 602094 archive bytes and 427917312 bytes process peak RSS
(including interpreter/imports). This is not an isolated model-memory measurement.
Original/changed controls and raw scalar receipts are in `boundaries/`.

## Explicit scope dispositions

- Six historical mixed-vector root-owned population-XGBoost entries were invalid.
  [#336](https://github.com/Avistian/r0/pull/336) replaces them with three explicitly named numeric-descendant fits while
  preserving the mixed root. Original root-owned fits remain unsupported by the
  actual-parent fitting admission. Their failed packet and exact controls remain
  retained in [#336](https://github.com/Avistian/r0/pull/336); they are not counted as successful current catalog cases.
- Frozen fitted policy append retains the original fitted model. Constructing a
  new source explicitly fits a new model. No automatic refit-on-append trigger is
  implied. Actual coupled-batch nested policies remain unsupported separately from
  supported frozen batch-reference fits.
- A frozen independent prototype bank can compose internal network innovations.
  Batch-reconstructed prototype populations with those innovations have no public
  adapter: the batch constructor accepts an exact standalone NetworkRecipe and
  the innovation compiler accepts NetworkRecipe/LatentNetworkSource. The UI now
  states unavailable combinations and available alternatives without promising a
  new algorithm merely because an old notice said follow-on.
- Source-specific choices and named adaptations remain in the catalog. This audit
  exercises the implementations; it does not independently establish fidelity to
  every paper or replace the source/research crosswalk.
- Interactive hosted Colab, downstream training benefit, every possible nested
  composition and all-seed validity are not established by this packet.

## Reproduction and retained failure policy

`initial-controller.txt`, `resume-controller.txt`, and `boundary-controller.txt`
preserve the exact scripts
used. Run with this repository's Python environment, explicit `PYTHONPATH=src`,
and OMP/MKL/OpenBLAS thread counts 1. Supply a fresh output directory to the initial
controller; both later controllers also take the prior packet directory. Copy
`scalar-boundary-helper.txt` to `/tmp/r0-hyperprior-boundary.py` for the final
controller, which uses the existing scalar routines only to explain refusals. The
controller stops at an unexpected failure and retains its traceback and archive
attempts. It never silently retries such a failure.

The resumed run reuses only previous PASS cases with identical preset names and
exact raw controls-JSON SHA256. Every reused case retains its original source and
packet path. The correction between those source heads changes only preset
assembly, not generator algorithms. Declared larger topology admission caps are
retried explicitly after retaining the default-cap refusal; they are not measured
peak memory and do not silently replace resource limits.
