# Combined cohort and mixed-root qualification

Source `15c883059e74d7739cd1686e2fa98d8408a809a8` combines PR336 and PR337
with the previously qualified Explorer integration. All `make check` gates pass:
4,107 default tests, 1 skipped and 6 deselected in246.12s (4m06s). Five focused
public cases pass: three mixed-root fitting lifecycles and two cohort diagnostics.
Training/evaluation CLI smoke commands remain unimplemented; no pass is claimed.

Fresh pointer/keyboard browser checks use the integration source explicitly bound
through `scripts/run_check.py` at `http://127.0.0.1:8797/`:

- The named support-only mixed-root XGBoost preset generates with its authored
  root retained and fitting bound to numeric descendant node1.
- The saved cohort exposes two exhausted returns and one unavailable task, four
  rejected attempts and sixteen first/returned context rows. Selecting another
  task changes the per-task report without pooling incompatible axes.
- Downloaded cohort JSON is retained. A path escape is refused, unavailable
  single-task downloads stay disabled and the active episode is unchanged.
- All17 pre-existing artifact files retain bytes and modification times.

Fixture preparation and browser interactions follow the parent slice scripts,
using a fresh `/tmp/r0-integrated-15c88305-browser-artifacts` output directory.
Browser checks have zero JavaScript exceptions. Source data, browser behavior,
local test evidence and downstream usefulness remain distinct claims.

The full catalog audit is ongoing separately; six invalid root-owned XGBoost
requests remain explicitly recorded in PR336. This does not establish support
for root-owned actual-parent fitting, full nested fitted-source workflows,
all-discarded pooled distributions, hosted Colab or downstream training benefit.
