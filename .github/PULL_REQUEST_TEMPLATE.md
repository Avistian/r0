## Summary

<!-- What changed, and why. Part of which issue, if any. Do not claim the issue is closed unless it is. -->

## Verification

Fill every row. Link `Evidence file` to a committed path (`docs/verification/...` or `docs/contracts/...`). Do not link to gitignored `docs/evidence/` logs as the only proof. Use `not run` or `not verified` rather than deleting a row.

| Claim | Status | Evidence file | Notes |
| --- | --- | --- | --- |
| Beta network scalar contracts (moments / range / KS at n=20k) | verified / not verified / not run | docs/verification/laws/network-beta-prior-v1.summary.json | |
| Generator seed atlas (N=50 fixed seeds, cheap `broad-v1` families; diff vs base) | verified / not verified / not run | docs/verification/seed-atlas/summary.json | paste the diff status; the HTML stays in docs/evidence/ |
| Existing Beta wiring and replay tests | verified / not verified / not run | tests/priors/test_network_beta_scalars.py | |
| Focused pytest for this change | verified / not verified / not run | | paste the command; raw logs stay in docs/evidence/ and are not the evidence file |
| `make check` (static + full sharded tests) | verified / not verified / not run | | |
| `make smoke` / `make eval-smoke` | not run | — | these targets are not implemented until T7 / T12 |
| Training usefulness / TabPFN comparison | not run | — | needs an authorized `agent:train` run; not claimed here |

Add rows for any other claim made in the Summary.

## Merge Danger

**Door:** <!-- one-way / two-way -->

**Blast Radius:** <!-- modules or surfaces this can break -->
