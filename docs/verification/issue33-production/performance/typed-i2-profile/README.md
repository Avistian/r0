# Partial profile of the slow matched I2 draw

This diagnostic uses the exact regression seed 174 request from the completed
[schema-conditioned comparison](../../../issue33-tabicl-reference/README.md).
The uninstrumented draw took 71.62 seconds; that is the timing evidence.

The instrumented process was deliberately interrupted with SIGINT after about
502 seconds, preserving cProfile statistics. It was still in sampling/custody
work. Its output-identity checks are therefore incomplete, not failures of the
completed comparison. Other verification jobs ran concurrently. **Do not use
these instrumented durations as throughput measurements.**

The partial counts reveal substantial repeated work: 4,338 joint-record freezes,
2,465,450 exact categorical-CDF checks, and 7,693,519 Fraction comparisons.
The categorical validation, parameter-count scans and operation-event lookup
are targets for exact optimizations. Independent custody validation must remain.

Retained evidence: [receipt and interruption](report.json),
[self-time/call counts](top_self.json), [inclusive counts](top_cumulative.json),
[interrupted stack](interrupted-stack.txt), and the
[historical diagnostic driver](profile-driver.py.txt). The driver runs the exact
retained comparison harness with the same request, one numerical thread and
4 GiB RSS monitor. Its 600-second watchdog is an outer limit; this particular
run was interrupted earlier to retain the partial statistics. The before/after
Python-source hashes match. Binary pstats remain locally at
`/tmp/r0-matched-i2-profile-174/profile.pstats`.
