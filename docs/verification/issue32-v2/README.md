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
`cpu-v2-notebook-report.json`. That local run does not establish GPU acceptance. The subsequent user-run GPU
archive is verified below; Drive persistence and runtime reconnect remain unverified.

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

No new GPU training or paid execution was launched by the agent. The failed v1 archive remains preserved.

## User-run Colab v2 archive

The user supplied `20261210T130855188586Z-full.zip` after running the pinned v2
notebook. Read-only archive inspection confirms **PASS**. No training was rerun.
See [machine-readable verification](archive-verification.json).

- Archive SHA256: `6b514ad876b27fed0665ccb7ed30dc4bd20ec00b50d3b0df0163d2671752036f`.
- Root manifest hash matches the report; all 17 complete checkpoint manifests and
  payload hashes validate. Each learning run retains distinct steps 775 and 800.
- All 27 curve files (steps 0 through 800 by 100 for three seeds) exist. Final
  curve losses match saved final predictions' recorded losses.
- Independently aggregated initial/final losses reproduce every reported task
  improvement. Classification cross-entropy recomputed from probabilities agrees
  within 3.14e-7. Regression aggregation uses retained loss records, not a new
  model forward pass.
- Median prior improvements: binary **17.64%**, multiclass **12.50%**, regression
  **39.54%**, exceeding the unchanged 5% threshold. All overfits and the failure
  checks pass. The intentionally broken mask is correctly rejected.
- All 60 retained recovery comparisons match exactly, including RNG and the
  cooldown transition. These are checks of retained evidence, not a fresh replay.
- 2,911 physical updates, 560.83 seconds, 2,346,102,784 peak host bytes: within
  the 3,000-update / 1,800-second / 8-GiB packet limits.

The full archive was successfully downloaded and is readable locally. This
supports the download step but does not demonstrate Drive persistence or an
actual hosted disconnect/reconnect. `hosted_walkthrough` remains `NOT_RUN`.

At inspection time, CI run 48548814740 failed the Fourier RFF saved-replay test
in `tests/generation/test_family_runs.py`: maximum absolute score difference
1.16e-8 against 1e-12 absolute tolerance. The local 4,199-test gate passed before
publication. This CI failure remains a separate unresolved delivery blocker;
issue #32 and PR #354 remain open/draft.
