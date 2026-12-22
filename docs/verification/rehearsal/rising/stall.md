# Why did a learner with 61 producers wait 54 seconds?

Start with the elapsed time that the learner could actually see. At the end
of the block taking the rising learner from 370,000 to 490,000 tables, the
learner waited 54.142 seconds for an input. The batch held 17 classification
tables of size 780 × 499. The longest wait occurred while acquiring a
batch, before that batch's memory transfer and forward pass.

## Trace it back to a source

In the retained `rise-a-490-v4` trace, find the update with `gid=914`.
Follow each slot to its attempts. For slot 38833 the accepted proposal
was the fourteenth. The first twelve included eleven predictability
refusals and one record-size refusal. These are selected events from the
same slot. The generator can explore proposals concurrently.

| Attempt, from zero | Family | Worker seconds | Outcome |
| ---: | --- | ---: | --- |
| 4 | graph/parents-mitra2 | 6.263 | Refused by the predictability check |
| 9 | graph/parents-extension | 2.697 | Retained record exceeded its limit |
| 12 | analytic/gp | 124.962 | Refused by the predictability check |
| 13 | fitted-tree/rf | 1.262 | Accepted |

The exact Gaussian process consumed 122.66 CPU seconds. Making the raw
table took 124.932 seconds of wall time. Screening 585 support rows and
running the out-of-bag filter used about 0.029 seconds combined. The
filter returned a p-value of 1. The accepted tree could only count once
every earlier proposal had a known outcome. Silently using the first
proposal to finish would preferentially select cheaper families.

The long proposal is the leading explanation for this stall. The
receipts do not record a complete overlap timeline, so adding their
durations cannot reproduce the queue wait. The distinction matters when
estimating the value of an optimization. A minute saved on a producer
can be worth anywhere from zero to a minute to the learner.

## How representative was the stall?

The following counts use only the proposals that contributed to an
acceptance decision. They exclude speculation beyond the final accepted
proposal. The family shares in the proposal distribution and the
post-screen training distribution can differ substantially.

| Stage A | GP proposals | Passed | GP CPU seconds | CPU on refused GP | GP share of all proposal CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 5,483 | 29 | 12,665.5 | 12,643.0 | 2.90% |
| Rising | 4,432 | 18 | 12,666.4 | 12,655.5 | 2.86% |

Only 18 of 58,500 accepted Equal-weight draws in the rising run were
exact Gaussian processes. The 6.5% quota applies to the whole group
during stage A. Changing how families are proposed or which tables pass
would change the training data. Faster computation of the same examples
leaves that scientific question separate.

The last batch in each of 24 rising windows accounted for 169.43 of the
589.58 seconds waiting for the queue. Even making every final batch
instantly available, holding everything else fixed, would leave
(602.21 − 169.43) / (7,807.71 − 169.43) ≈ 5.67% input wait, including
transfers. Reaching the 5% line needs about 223 seconds of savings.
The largest single stall suggests where to start debugging. Typical work
and the rest of the queue matter too.

## Reproduce the refusal on one CPU

This needs the project environment and the same prior implementation.
It uses no development tables. For a before and after timing, run it once
at the training revision `e86d6dde` and once with the phase change. Use
the same idle CPU and thread settings for both. The digest below is the
one observed locally. CPU libraries and instruction sets can vary.

```sh
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/scripts/mixture366:$PWD/scripts/mixture367"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python - <<'PY'
import cProfile
import pstats

import torch
from graph_supply import equal
from graph_supply.graph import Refused

torch.set_num_threads(1)
proposal = equal.proposal(4271243821, classes=8, rows=780, width=499)
assert proposal.family == "analytic/gp"
stats = {}
profiler = cProfile.Profile()
try:
    profiler.runcall(equal.admit, proposal, stats, fingerprint=True)
except Refused as exc:
    assert str(exc) == "unpredictable"
else:
    raise AssertionError("admission changed")
print(stats["sha256"], stats["raw_s"])
pstats.Stats(profiler).strip_dirs().sort_stats("cumulative").print_stats(15)
PY
```

The raw input and target digest was
`62a3b203cf6270863406b2bbd5e31558c2e75e00717671ddcb6b587108ad0c3e`.
The local profiler attributed 83.82 of 86.44 seconds to covariance block
construction. The eigensolve itself took 0.41 seconds. Support contained
1,292 rows including 512 calibration rows, 499 features and 48 combined
kernels. The cost of evaluating many kernels over many pairs of rows
dominated this case.

## Keep the distribution fixed

The [kernel implementation](../../../../src/r0/modules/priors/lib/kernels.py)
limits the spectral phase before taking the cosine. For finite cycles
`x`, modulo one can use `x - floor(x)`. Truncating toward zero instead
changes how negative phases are reduced. A second subtlety is that
floating-point rounding can differ in the two directions of one pair.
The faster code still computes both directions. The original numerical
limits and error ordering remain in place.

The [independent dense check](../../../../tests/priors/test_graph_supply_gp_phase.py)
uses the original remainder operation in both precisions, tests sums and
products, verifies the factorization and retains refusals. An additional
local comparison covered dense and blocked paths, both signs, repeated
coordinates and both sides of the phase cap. All 146 successful cases
preserved covariance bytes and metadata, and the 114 errors matched.

To measure runtime separately from profiling, run the exact same call
without the profiler, once per fresh process. Take the difference of
the before and after readings of each clock, `time.process_time()` for CPU
and `time.monotonic()` for wall time.
The local test used one thread, with separate CPU work scoring validation.

| Order | Phase calculation | CPU seconds | Wall seconds |
| ---: | --- | ---: | ---: |
| 1 | Original | 72.08 | 79.20 |
| 2 | Fractional part | 58.25 | 63.97 |
| 3 | Fractional part | 58.58 | 64.36 |
| 4 | Original | 79.68 | 87.43 |

Mean CPU time fell from 75.88 to 58.41 seconds, about 23% on this one
expensive draw. The input and target digest and refusal matched in all
four executions. These timings do not estimate the speedup across
families, nor do they establish a change in end-to-end MFU.

This optimization was tested separately after the stall. Both training
runs used the original operation throughout. Neither trained on the
rejected table. A useful next test would compare exposed wait for the
same fixed workload, queue size, producer count and hardware, preserving
the order of acceptance and all refusals.
