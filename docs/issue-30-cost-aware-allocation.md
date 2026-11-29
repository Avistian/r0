# Cost-aware generator allocation

`allocate_cost_aware(template, estimates)` implements an explicit estimated-compute
allocation candidate for M30-01. It is not adaptive feedback, a learned mixture,
or a measured runtime guarantee. It does not read evaluation or model outputs.

Each `GenerationCostEstimate` records a stratum key, positive integer microseconds
per proposed task, and an evidence reference. References identify authored
assumptions or retained measurements; the allocator does not authenticate a report
or infer that measurements transfer between machines. Include failed proposals
and orchestration overhead when estimating cost. Archive bytes are not compute.

The allocator reserves every task minimum first. It interprets the remaining
weights as desired compute shares, divides those shares by estimated task costs,
and apportions the remaining task count using exact rational arithmetic and
largest remainders, with ties broken by stratum key. Zero share preserves a task
minimum but receives no residual allocation. At hierarchical branches, weights
specify conditional compute shares; leaf weights divide only their branch's share.
The derived fixed plan retains requests, global start, and shard-size overrides.
Its hierarchy is flattened into explicit quotas; the receipt retains the original
hierarchy and exact rational residual probabilities.

For example, with two equally weighted families costing 1 and 3 microseconds,
14 tasks and a minimum of one per family, residual allocation is 9 cheap tasks
and 3 expensive tasks. Including the floors gives counts 10 and 4 and estimated
cost 22 microseconds. Changing the hierarchical compute weights to 1:3 gives
counts 7 and 7 and estimated cost 28. Integer rounding and mandatory minimums
mean realized compute shares need not exactly match the requested shares.

An optional `estimate_limit_microseconds` rejects the completed allocation if its
estimated cost exceeds the limit. It does not reduce the requested total, discard
floors, or cap actual execution time. Existing per-task guarded limits still apply.
This is a fixed-task-count policy, not an optimizer that maximizes tasks under a
hard compute budget.

`CostAwareAllocation.to_json()` records the template, costs and evidence references,
exact probabilities, derived plan, and estimated total. `cost_allocation_from_json`
recomputes the allocation and rejects altered results. `run_cost_aware_shard`
binds that receipt to the output directory; even changed evidence producing the
same quotas is rejected on resume. `load_cost_allocation` and
`inspect_cost_allocation` provide reload and output accounting. Actual compute and
training consumption are explicitly NOT_MEASURED in the policy report.

The public Python API is available through `r0.modules.generation`. The existing
coverage execution/archive path is reused. Notebook policy
selection, retained pilot-cost estimation, adaptive updates with approved feedback,
and comparative equal-compute experiments remain separate work. This component
does not close all M30-01 or M30-02 requirements or qualify the 100M campaign.

## Command-line use

The tiny `configs/generation/cost-aware-example.json` request embeds a coverage
plan and explicit authored cost assumptions. Its 14 tasks allocate 10 cheap and
4 expensive proposals with an estimated total of 22,000 microseconds. These
numbers demonstrate allocation arithmetic; they are not measured timings.

```bash
r0 plan-cost-aware --config configs/generation/cost-aware-example.json --out allocation.json
r0 generate-cost-aware --config allocation.json --out generated-cost --shard 0
r0 inspect-cost-aware --config allocation.json --out generated-cost
```

Run each planned shard separately (indices 0 through 5 for this example).
Repeating `generate-cost-aware` resumes that shard and skips committed tasks.
Repeating `plan-cost-aware` preserves an identical allocation file; a changed
request is refused if that path already belongs to a different allocation.
Use a new allocation path and output directory for a different policy.
`--quiet` suppresses successful command output while preserving errors.

Request JSON has exactly four fields: `version` (`cost-aware-request-v1`),
`template` (a saved coverage-plan object), `estimates` (one object with `key`,
`microseconds`, and `evidence` per stratum), and `estimate_limit_microseconds`
(a positive integer or null). The 16 MiB request limit bounds input reads.
Estimate validation and budget rejection happen before publishing the allocation.
The receipt embeds all inputs and results so generation never re-estimates costs
on resume. Local cost-model errors can still make actual generation much slower.
