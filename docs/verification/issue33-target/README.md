# Target-configured delivery comparison

This extends the original issue-33 matrix to an explicit workload, learner,
resource envelope and datasets-per-update setting. All conditions use the same
sequence and update schedule. The [runbook](../../issue33-a100-qualification.md)
separates CPU preparation, user-started A100 measurements, raw audit and priced
reporting. No new GPU run was performed by the agent.

## Completed local packet

The CPU packet completed in 137.037571 seconds with four tasks, batch size two,
three repeats of seven conditions and worker-change recovery. The independent
standard-library audit checked 21 comparison cases, 2,688 query targets and 48
retained archives. It checked the declared manifest/configuration, condition
settings, archive custody, task order, batched updates and rollback counts.

- [Exact input configuration](cpu-target-config.json)
- [Compact result](cpu-target-summary.json)
- [Independent audit receipt](cpu-target-audit.json)
- [Batched recovery witness](cpu-target-recovery.json)

Reproduce on CPU with a fresh output directory:

```bash
PYTHONPATH=src python scripts/delivery_benchmark.py \
  --target-run docs/verification/issue33-target/cpu-target-config.json \
  --device cpu --seconds 360 --repetitions 3 --out /tmp/r0-target-reproduction
python scripts/audit_delivery_packet.py /tmp/r0-target-reproduction
```

The retained packet is local at `/tmp/r0-target-delivery-batch2-fixed`; its complete
raw files are not tracked here. The JSONs above are receipts and summaries, not a
substitute for the raw packet. A fresh clone regenerates new timing evidence.
The receipt records starting HEAD `986087e5` and the runtime change patch hash.
A later guard rejecting single-update recovery and CLI conflict checks do not
alter this successful two-update recovery path. Subsequent repository checks cover
the final source. These timings are correctness diagnostics, not a CPU throughput
recommendation or A100 forecast.

The new priced report processed this packet using explicitly fictional `TEST`
prices. That verifies end-to-end parsing and arithmetic; it is not a provider
quote or settled cost. See [cost reporting](../../issue33-measured-cost.md).

## Review counterexamples and repairs

Two independent review axes inspected the changes. The specification review found
that the older auditor could accept a deleted saved archive directory and swapped
condition labels. Both were reproduced against the starting auditor, which exited
zero. The new auditor binds settings to the frozen plan and reconciles retained
archives with written/evicted events. CLI regression tests now reject both cases.
The raw counterexamples are local at `/tmp/r0-cost-audit-red-xpksxi62`.

The standards review found no documented violations. Its configuration ambiguity
was resolved by rejecting contradictory explicit CLI device settings. Public
recovery now rejects a one-update schedule because it cannot demonstrate rollback.
The original small-workload packet still passes the strengthened audit.

An initial custom-storage diagnostic failed because pilot/recovery cache defaults
exceeded the caller's smaller storage allowance. That attempt remains at
`/tmp/r0-target-delivery-batch2`; the allowance propagation was repaired before the
completed fresh packet above. No failed attempt was counted as successful evidence.

## Historical GPU evidence and remaining work

[The owner-supplied earlier report](historical-gpu-summary.json) records a completed
Colab comparison, 368.563 seconds, exact cross-mode identity and overlapping timing
ranges. Its source report hash is retained. The complete historical raw packet was
not independently audited in this pass. It must not be relabeled as current A100
qualification, nor should its no-separated-winner conclusion be erased.

Current A100 fit, supply contention, intended storage behavior, finite startup GiB
and long-run costs remain unmeasured. Use the same frozen workload and batch in the
new runbook, retain the full packet, and apply actual prices. A no-separated-winner
result can satisfy the comparison requirement when the recommendation explains
its limits. Issue closure also requires review and delivery to `main`.

## Repository checks before generator follow-up

`make check` passed: 4,302 passed, one skipped and six deselected, including
formatting, lint, types and module boundaries. `make smoke` passed with 211 physical
updates and exact recovery. These checks cover the delivery/cost changes before
the separate generator-speed follow-up. No `eval` CLI is available in this checkout;
no evaluation result is claimed.
