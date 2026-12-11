# Fresh diagnostic before the aggressive optimization experiment

At source `8a84b549`, the same retained typed-I2 regression seed 174 completed
under a 120-second / 4 GiB supervisor. Arrays and source-task identity matched
the original successful draw. The runtime tree fingerprint was unchanged before
and after. See [report](report.json) and [worker receipt](worker.json).

A separate worker sampled Python stacks every 10 ms of process CPU time using
SIGPROF. It collected **5,416 samples**, with 647,045,120 bytes observed peak RSS.
The 55.83-second instrumented process duration is **diagnostic, not a new speed
measurement**. Signals can be deferred inside C calls; sample counts are not
exact function times or disjoint wall-time percentages. Import/setup samples
are included. All other agent tests and generation were paused for this run.

The largest sampled Python leaves include operation-event scans (620), event
path validation (386 plus its generators), `typing.cast` (377), categorical
selection (262), joint-record validation (246), function admission (244), and
construction comparison (236 plus its generator). Inclusive stacks contain
joint freezing in 2,223 samples and custody validation in 3,825; these counts
overlap and must not be added together. They motivate algorithmic investigation,
not removal of validation or a promise of subsecond generation.

[Leaf](leaf.json), [inclusive](inclusive.json), individual `stack-*.json` records
and [sampling metadata](sampling.json) retain the observations. The two exact
executed harnesses are kept as `.py.txt`; copy them to their declared `.py` paths
or consistently relocate the driver, child, existing source checkout and the
retained original comparison cohort. Run the driver using the existing project
Python environment. It uses the original cohort's benchmark helper and its
recorded cardinalities/budgets, supervises the child, then compares output and
source fingerprints. The original source cohort is identified by its path and
SHA in the report; no model, data, package or cloud operation is required.

The working implementation remains the fallback. Experimental source is kept
in isolated checkouts. Under the user's revised acceptance rule, a candidate
must preserve correctness and demonstrate better performance to replace it;
subsecond generation remains a stretch goal rather than the acceptance gate.
