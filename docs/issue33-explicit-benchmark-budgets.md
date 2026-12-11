# Explicit budgets for sustained qualification

The sustained runner now requires complete, versioned time reservations before
packet preparation. This repairs the fixed 120/270-second supply attempt limits
and shared delivery phase fractions. It does not qualify the withdrawn 256-task
preset or infer a safe duration from a short smoke run.

## What is reserved

| Experiment | Pilots | Comparisons with three repeats | Additional attempt |
| --- | ---: | ---: | --- |
| Supply, one fixed batch candidate | 1 | 24 | 1 resident trace |
| Delivery | 11 | 21 | 1 restart/worker-count recovery |

Supply reserves the maximum eight-condition matrix, even if a hardware guard
subsequently skips a condition. Delivery keeps both file formats and all seven
stream/saved/cache conditions. Full-manifest warmup, complete measured cycles,
task identities, four-pass delivery schedules and acceptance thresholds remain.

Each attempt has its own wall-time cap, including startup, generation, warmup,
measurement and teardown. Unused time can remain available but does not increase
another attempt's cap. Before starting an attempt, all remaining reserved caps
must fit. Insufficient time is recorded without starting a shortened attempt.

An additional experiment `overhead` allowance covers orchestration and reports.
`min(10, overhead / 10)` seconds are reserved for cleanup; the remaining overhead
can absorb setup and control costs. An explicit experiment can exceed the old
one-hour limit only within its admitted full budget, bounded by 24 hours.

## Frozen configuration fields

`run.json` must contain `benchmark_budgets` with version
`explicit-attempt-budgets-v1` and two objects:

| Object | Required positive seconds fields |
| --- | --- |
| `supply` | `pilot`, `comparison`, `diagnostic`, `overhead` |
| `delivery` | `pilot`, `comparison`, `recovery`, `overhead` |

For one batch candidate and three repeats:

- Supply total = pilot + 24 × comparison + diagnostic + overhead.
- Delivery total = 11 × pilot + 21 × comparison + recovery + overhead.

The public `r0.modules.delivery.plan_benchmark_budget` reports these counts and
totals. Local legacy benchmark callers can omit explicit budgets; a new sustained
Modal packet cannot. Do not copy fixture durations from tests into a paid plan.

`run.json` also requires `stage_budgets` with version
`qualification-stage-budgets-v1`:

- `cpu_steps`: seconds for each of `prepare-replay`, `audit-inventory`,
  `check-dimensions`, `export-compact`, and `prepare-rolling`.
- `gpu_auxiliary_steps`: seconds for `supply-audit`, `delivery-audit`, and
  `delivery-cost`.
- `step_overhead_seconds`: extra startup/teardown allowance added to each stage.
- `phase_overhead_seconds`: staging/control allowance, including at least the
  ten-second phase cleanup reserve.

Benchmark stage caps are their complete experiment totals plus step overhead.
Each prepared-training stage cap is the frozen training wall allowance plus step
overhead. CPU and auxiliary stages also receive step overhead. Admission requires:

1. Each complete benchmark fits `resources.benchmark_seconds`.
2. Each stage including overhead fits `resources.step_seconds`.
3. All CPU stages plus phase overhead fit `resources.cpu_seconds`.
4. All GPU benchmarks, audits, cost report and three training stages plus phase
   overhead fit `resources.gpu_seconds`.
5. Each phase plus artifact retention stays within the 24-hour function limit,
   and the allocation scenario stays inside the declared cost allowance.

Runtime checks the remaining stage reservations again after staging and before
each command. It does not silently clip a sustained stage to remaining time.
The plan records the full schedule; changed policy/configuration needs a fresh
packet. Smoke mode retains its prior bounded behavior.

## How to choose a real next plan

The medium smoke demonstrated 4,096 × 64, medium model, batch four. Its compact
path consumed eight datasets in 6.849 seconds; rolling recorded eight generated
datasets over 110.472 generation seconds in a different window. These are pilot
observations, not upper bounds or a steady-state supply result.

Use the per-stage logs and representative generator tails to propose attempt caps,
then sum the entire matrix above. Include repeated resident preparation, full
warmup cycles, delivery's four passes, recovery, failed attempts, and generation
while the GPU allocation is active. Increasing only the outer resource timeout
cannot supply an undersized inner cap. A mathematically admitted budget can still
be empirically too small; admission is not performance qualification.

Keep the original families, shapes, batch, thresholds and IDs in the comparison.
If the full schedule cannot fit the time/cost envelope, propose a separately
versioned experiment or staged execution plan for review; do not silently reduce
conditions, counts or exposure to make admission pass.

**The old sustained launch instructions remain blocked.** A concrete replacement
requires reviewed timing assumptions and a complete allocation estimate. No new
paid run was performed for this repair. The final disk recommendation still needs
sustained observations, task/recovery reconciliation and cost accounting.
