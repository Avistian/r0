# TabForest script fitting base

`TabForestRecipe(base_size=10000)` now admits the source script's larger
independent Gaussian fitting population. The default remains 1000, and the
paper setting 1024 remains distinct. Batch rows, categorical transforms,
role-keyed streams and backend settings are unchanged. This is the existing
r0 adaptation of the source algorithm, not bitwise upstream reproduction.

Only `tabforest-sqrt-fitted-tree-plan-v1` extends the fitting-row envelope to
10,000. Generic fitted plans, actual-population fitting and XGBoost retain their
existing row bounds. Shared frozen tables and their decoder admit up to 19,999
nodes, the binary-tree bound for 10,000 fitting rows. Each fitted realization
still checks its particular row/depth bound; global node/tree budgets, synthetic
cell limits and caller-owned parameter/workspace admission remain enforced.
The saved fitting-population decoder uses the validated plan's row bound.

The regression test initially failed at the old request bound. It now generates
a 10,000-row fit with more than 2,047 nodes, compares predictions on the fresh
64-row task against a separately fitted sklearn tree, reopens JSON, and saves
and reloads an archive with backend fitting disabled. It also rejects a false
1,024-row plan attached to that fit, a base above 10,000, and an insufficient
caller budget. Legacy generic plans continue to reject 10,000 rows.

Raw focused evidence is ignored under
`docs/evidence/issue-28-tabforest-script-base/`. These checks do not establish
latest-head full-suite acceptance, hosted Colab operation, or 100M capacity.
The existing campaign presets and notebook source pin are unchanged.
