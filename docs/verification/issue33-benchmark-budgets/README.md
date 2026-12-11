# Complete benchmark budgets and CPU-only calibration

The explicit-budget runtime preserves workloads, full cycles, comparison passes,
thresholds and replay/recovery checks. It replaces accidental inner time limits
with declared per-attempt caps and complete schedule admission. Controlled-clock
regression tests cover expensive setup, near-cap trials, no truncation and future
reservations. They are scheduling tests, not empirical throughput measurements.

`make check` passed: **4,623 passed, 1 skipped, 6 deselected**. Static checks passed.
The CPU-only launch/plan option was added afterward and all **43 focused Modal
integration tests** passed on the combined checkout. Mocked-provider tests verify
that CPU-only completion never calls GPU execution, default execution still does,
and failed CPU preparation prevents it. Both slices received static review.

Final combined `make smoke` passed: **211 updates**, exact recovery, 15.231594
charged seconds and 543,342,592 peak process-tree bytes. After 100 controlled
steps, regression loss fell 0.204895640→0.007792971, binary
1.011964679→0.000049709, and multiclass 1.799789667→0.000078436.
`make eval-smoke` was attempted afterward; the CLI still has no `eval` command.
The error is retained rather than represented as a successful evaluation.

Files retain the [check output](check.txt), [Modal integration output](modal-integration.txt),
[smoke report](smoke.json), [losses](losses.json), [eval error](eval-smoke.txt), and
[source scope](environment.json). The current source was uncommitted during checks.
Historical full-suite and A100 smoke results remain separate evidence.

The [96-task CPU-only candidate admission](cpu-calibration-admission.json) is an
offline constructor/budget check using copied caller quotes. Its scenario estimate
is $8.751456, with zero GPU allocation seconds. No task generation, Modal call or
paid run was performed for this check; actual CPU timings remain unmeasured.
Follow the [CPU-only guide](../../issue33-cpu-calibration.md) for user execution.

The former sustained preset remains withdrawn. Versioned caps and arithmetic
admission do not establish that the real workload finishes within those caps.
Further timing/cost review precedes the sustained GPU comparison and final disk
recommendation. CPU calibration is not CPU/GPU overlap qualification.
