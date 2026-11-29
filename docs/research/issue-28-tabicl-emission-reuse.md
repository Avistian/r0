# Reuse validated source evaluation within one emission

Public TabICL population, scalar, converted and addressed emitters each perform
one complete population replay. Previously the nested addressed emitter performed
six replays. Internal emitters now reuse children already validated by their
caller. Converted/addressed validation returns fresh local source tensors, which
are reused for that same emission instead of regenerating them through nested
public entry points.

There is no global cache, cross-call trust token, or stored mutable `TrainingTask`.
Public generation still checks current source custody and conversion replay.
Archive decoding remains fully validated. Tests deliberately modify a frozen
source with `object.__setattr__` to check rejection at the next public call, and
mutate emitted tensors to check isolation between calls. Non-CPU emission keeps
its device-specific evaluation after CPU custody checks; GPU behavior has not
been run in this environment.

A retained before/after fixture reduced counted full population realizations
from six to one. Its recipe JSON, mechanism JSON, source/episode identities and
all emitted tensors were identical. One local emission measured 1.49 seconds
before and 0.37 seconds after; this is a fixture timing, not a production benchmark.
The existing two-table CLI example measured 53.45 seconds before and 34.72 seconds
after under concurrent local work. All archive payloads matched byte-for-byte;
new ZIP container timestamps naturally differed.

This removes one source of redundant work. Construction/decoding still repeat
some checks, intermediate envelope serialization remains, and native batch
execution is not implemented. These timings do not establish 100M throughput or
storage readiness. Full-check acceptance of the latest change remains pending.
