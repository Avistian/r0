# Generator branch support integration

PR #125 includes the remaining issue #27 qualification and launch-support code
from the historical branches. This restores measurement tooling; it does not
turn historical measurements into qualification of the current generator.
The issue #126 explorer controls remain separately scoped.

## Local qualification

From a clean committed checkout, run a bounded CPU preflight:

```sh
python3 scripts/run_check.py python scripts/qualify_generators.py \
  --families polynomial gp composition --sizes small \
  --task-types regression --repetitions 1 --out /tmp/r0-qualification
python3 scripts/run_check.py python scripts/qualification_failure_walkthrough.py \
  --out /tmp/r0-qualification-reporting
```

The qualification command records source/driver identities, individual launches,
wall limits, address-space limits, generation/save timings, and replay outcomes.
Interrupted, unknown-launch, failed, saved-only and verified cases remain distinct.
The restored CI preflight runs only these three small cases and reporting checks;
it does not run the full qualification grid.

Use `--suite broad-v1` or `--suite tabiclv2-adapted-v1` for the existing issue #27
sampling-profile matrices. These finite catalogs cover their declared function
families, not every newer graph, shared-population or observation composition.
`--sizes large` is an explicit potentially expensive local workload. The runner
never extrapolates a failed case into a qualified throughput result.

`verify_qualification.py ROOT` audits the fixed three-repetition saved measurement
format without generating new tasks. `report_diversity.py --help` describes the
sampled-suite audit; it distinguishes selected settings, saved tasks and completed
verification. Both require retained artifacts, not estimated coverage counts.

## Device comparisons and estimates

`check_device_agreement.py --candidate cpu --plan-only --out PATH` prepares the portable comparison
matrix. CPU comparison tests do not establish CUDA agreement. Explicit CUDA checks
require a suitable device. `estimate_modal_generation.py --result RESULT --config
CONFIG` reads a complete retained result and projects a matching larger request;
it never launches compute, and does not establish storage cost or 100M throughput.

The existing guarded Modal launcher now budgets and retains the comparison phase,
including failed/time-limited comparisons. Cloud execution still requires the
existing authorized workflow and caps. This integration does not execute cloud
work or change dependency versions.

## Provenance

Restored code commits: `180eab96`, `3dd2d3b4`, `0781f1aa`, `93d84f33`,
`cf560e39`, `09da3250`, `ab77ca50`, `f1cc23cc`, `610fd766`, `07252a16`,
`b00bbb4d`, `c871ae79`, `5b1b1d49`. Existing current generator APIs and workflow
settings are preserved. Historical measurement-result prose was not imported as
current evidence.

## Integration verification

On source `d0468417de50ef20fa13180d02345493f06326ff`, the 29 focused
device-agreement, Modal-estimate and launch-admission tests passed. Full commit
hooks passed. The CI-shaped polynomial/GP/composition preflight completed all
three small CPU cases; its cases and limit probes used 10.6 seconds of subprocess
wall time on the local shared verification environment (not a hosted timing).
The interruption-reporting walkthrough passed. A separate three-task fixed linear
run passed the saved qualification auditor, and a one-task sampled linear run
passed the diversity auditor; both audits generated zero new tasks. These small
fixtures establish tool integration, not broad-family throughput, CUDA agreement,
100M feasibility or cloud execution. Raw receipts remain gitignored under
`docs/evidence/issue-125-branch-integration/`.
