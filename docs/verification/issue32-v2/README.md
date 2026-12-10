# Approved v2 verification evidence

The user approved the [cooldown experiment](../../specs/0032-training-v2.md) after
inspection of the failed v1 Colab archive. V1 remains unchanged as an experiment;
its failed acceptance is not replaced by these local checks.

## Source and notebook

Source revision: `380aa3e9bcde9741de4f18e212f2274b1ec92119`.
`notebooks/training-v2.ipynb` selects `colab-verification-v2` by default and fetches
its immutable source pin before checkout. The generic training notebook remains
available for ordinary experiments and the original v1 packet.

All seven v2 notebook code cells executed locally with the explicit
`cpu-smoke-v2` selection, not the GPU acceptance packet. The real W&B SDK ran
offline; overfit tracking recorded no failures and the actual final LR was 0.0001.
The report and full archive were generated. See `notebook-v2-local.json` and
`cpu-v2-notebook-report.json`. GPU learning acceptance, hosted setup, Drive and
browser interaction remain NOT_RUN for v2.

## Behavioral checks

All 30 focused training/CLI tests passed. Retained RED logs show the missing
schedule, v2 routing and curve-recording interfaces before implementation.

- Stage-local cooldown boundaries, including an odd number of updates.
- Actual optimizer LR equals recorded LR.
- Resume across cooldown onset yields identical subsequent task IDs, losses and
  final weight fingerprint, while replay consumes the original physical budget.
- Frozen v1/v2 documents reject schedule substitutions.
- Analytic uniform-class predictions verify binary grouping and recorded losses.
- A real four-update CPU learning stage writes measurements at 0, 3 and 4,
  retains initial/final predictions, and returns only the final scores.
- CPU v2 verification retains overfit checkpoints75/100 and recovery25/50,
  and exercises the cooldown transition during matched recovery.

Both independent reviewers found no substantive standards or specification issues
in the v2 source/config/test diff. Their review was read-only; local execution
results are author evidence. The scientific acceptance thresholds, seeds, task laws,
architecture and aggregate limits remain the original values.

No new GPU training or paid execution was launched by the agent. The next hosted
run must use a fresh directory and preserve the failed v1 archive.
