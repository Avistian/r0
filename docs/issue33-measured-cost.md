# Price the matched delivery measurements

Run this **offline after** a completed delivery packet. It allocates no hardware.
The report applies your declared whole-host allocation price to the actual elapsed
measurements. It is an economic scenario based on measurements, not an invoice,
a current provider quote, or permission to spend.

Create `pricing.json` with these four fields. The numbers below are arbitrary
arithmetic examples in a fictional currency; replace them with your allocation's
actual rates and currency before making a decision:

```json
{
  "currency": "TEST",
  "allocation_cost_per_hour": 1.0,
  "storage_cost_per_gib_hour": 0.0,
  "rate_source": "arithmetic example only; replace with your quote and date"
}
```

The allocation rate is positive and covers the **entire measured host**, including
its CPUs and GPU. Set the storage rate to zero only when storage is included or
when intentionally examining an explicitly labeled zero-storage-price scenario.
Do not add summed worker CPU seconds to allocation seconds: producers overlap.

```bash
python scripts/report_delivery_cost.py /data/delivery-packet \
  --pricing pricing.json --out /data/delivery-cost.json
```

Use a new output file outside the packet so the source evidence remains immutable.
Keep the packet, pricing file and result together for review. The report retains
hashes of pricing, the source report and every packet file. First it runs the
standard-library packet auditor; incomplete packets, inconsistent task/update
traces, missing conditions, and failed archive/recovery checks cannot produce a
successful economic comparison. It additionally reconciles cumulative pass cost
with raw pass events and consumed-target/update prefixes.

## What the result means

- `matched_workload`: cost per supervised query target at **1, 2 and 4 cumulative
  passes**, including measured worker startup, generation, serialization, reads
  and training up to that prefix. Later final checkpoint/teardown time is excluded
  from a pass prefix and charged in the full attempt and experiment totals. Each condition includes repeat count, minimum,
  median and maximum. New packets use the sampled full-case directory peak, including checkpoints,
  logs and task archives. Legacy packets fall back to archive/receipt TaskStore
  peaks, which exclude checkpoints, logs and staging. Each cost-budget case labels
  its `storage_scope`; neither is an occupancy integral or guaranteed peak.
- `matched_budget`: a common monetary budget that every completed case reached,
  and the actual completed query targets by that budget. Allocation times may
  differ because each case's storage charge differs. No fractional optimizer
  update is counted.
- `observed_reuse`: measured pass points where each saved/cache mode had lower
  median cost than streaming, and points with at least three repeats and fully
  separated ranges. These are descriptive comparisons, not statistical
  significance or an exact break-even estimate. Nothing is interpolated between
  passes or extrapolated beyond four passes.
- `experiment`: the whole packet's elapsed allocation cost, all attempted pilot,
  failed, comparison and recovery runs, plus unassigned wall time. It uses the
  supervisor's sampled aggregate retained-packet storage peak throughout. Sampling
  may miss transient peaks. This total is
  separate from strategy cost: retaining every comparison packet is an experiment
  expense, not the storage footprint of running one strategy.

The input packet still determines measurement scope. CPU results do not qualify
A100 operation; application-cache misses do not establish cold OS page-cache
throughput. Transfer, provider billing increments, post-run evidence retention,
and retries outside the packet are excluded and must be budgeted separately.
This report does not determine production startup GB; combine target-host supply
measurements with the [finite storage planner](issue33-production-supply.md).
