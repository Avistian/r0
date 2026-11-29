# Fresh fixed-shape tree and mixed campaigns

`TabICLFixedSCMRequest` and `sample_tabicl_addressed_scm` extend the addressed
source workflow to pure tree and mixed noncausal MLP/tree generation. The existing
pure-MLP request and archive versions remain separate. Mixed family selection
uses the source 70/30 law once per logical subgroup; it is not resampled for each
table. Finite campaigns need not realize exactly those proportions.

Logical batch/group/subgroup coordinates derive from global task identity.
Execution ZIP grouping, worker order, resume offset and requested output count
never select the family or its parameter streams. A table's class count is
sampled before its mechanism. Tree architecture, fit targets and backend streams
have a separate address domain, with fixed-width seed/coordinate encoding.

The CLI runner accepts topology `tabicl-fixed-scm` with a complete serialized
request. Examples are `configs/generation/tabicl-fixed-tree-cpu.json` and
`configs/generation/tabicl-fixed-mix-cpu.json`. Both use small fixed shapes for
local verification. They are not production coverage prescriptions.

```sh
python3 scripts/run_check.py r0 generate \
  --config configs/generation/tabicl-fixed-tree-cpu.json \
  --out /tmp/r0-tabicl-tree
```

Repeat the same command to resume. Substitute `tabicl-fixed-mix-cpu.json` for the
mixed policy; use a separate output directory for each request. Construction
and emission use CPU; resume validates stored request/address/source records
without invoking fresh construction or backend refitting.

This path uses caller-fixed rows/features/splits and noncausal MLP geometry.
Source shape distributions, causal MLPs, split repair/retries, wider campaign
coverage and production batching remain outstanding. NumPy RNG and r0 CPU tree
settings qualify source fidelity. Allocating 100M task identities is planning,
not evidence of affordable runtime, storage, or sufficient scientific coverage.

The mixed example deliberately starts at task 4 with construction seed 0 to
exercise an MLP and a tree across a subgroup boundary. This is a small routing
fixture, not a sampled mixture-frequency estimate. Retained local CLI evidence
contains two pure-tree outputs and this two-family pair. Repeating each command
reported zero newly generated tables and preserved both ZIP hashes. The observed
initial runs took 0.69 seconds (tree) and 2.66 seconds (mixed) in this environment;
these small selected examples do not estimate broad production throughput.
