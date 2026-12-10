# Issue 33 implementation review

Base: `2fa5b4edf7e764af81e0caeadedd2c3d8916f6c3` (fetched origin/main).
Initial implementation: `1ebd55b31a585d4a8bc448af335f681bd4788e46`.
Review repairs: `95b51953ce538a4890958389f4d61823c06edb1d`.

Two independent fresh-context agents reviewed the complete initial diff read-only.
Their findings below are retained; subsequent acceptance does not erase the initial
REJECT. They did not run tests. Executed checks are documented separately.

## Standards

Initial findings: 2, both P2. The accounting flag only compared event counts,
allowing mismatched identities or targets to pass. The optimizer recovery witness
compared tensors but omitted scalar parameter-group settings and state structure.
Both violated the repository requirement that verification claims match the
executed procedure.

Re-review at `95b51953`: both resolved. Accounting now joins exact key/task/exposure/
target values with episode IDs and cumulative update counters. Recovery checks
state keys, sequence structure, scalar optimizer settings and numerical tensors.
Retained counterexamples change consumed target counts and optimizer learning rate.
No remaining findings within the re-review scope.

## Spec

Initial result: REJECT, 4 findings. P1: resource exhaustion did not stop subsequent
campaign cases; durable copies lost prior transfer-budget charges. P2: recovery
could exceed its phase cap; recovery did not roll back a completed update.

Re-review at `95b51953`: all four resolved by static inspection. Global host/GPU/
storage exhaustion latches; copied budget custody carries settled or conservatively
reserved charges; recovery has both phase and aggregate deadlines; recovery rolls
back one completed update and reconciles physical versus logical progress.
No remaining findings within the re-review scope. No scope creep identified.

A further focused review of the persisted-LRU delta (delivered in `2f0576a3`)
found no actionable defect. The regression uses descending task keys to distinguish
request recency from filename ordering after restart.

Final totals: Standards 0 remaining (2 resolved); Spec 0 remaining (4 resolved).
Hosted GPU execution and hosted Drive recovery remain NOT_RUN, not review passes.

## Independent final CPU packet check

After the static review, the spec reviewer independently recalculated the final
packet using raw JSONL rather than the implementation's audit helper. No training
or test suite was run by that reviewer.

Observed: 21 cases, 5,376 consumed targets; identical content/order traces; baseline
8 physical recovery updates and restarted branch 9 physical / 8 logical updates,
with exposure 4 repeated. The combined physical budget is 17. The common allocation
horizon is 4.587641893998807 seconds: twenty cases finish 256 targets by that point;
`cache-stored-pressure`, repeat 2, finishes 248. Copied custody charges
164.18098300999918 seconds, including the 3.9108466249999765-second transfer.
All 782 copied payload files match their receipt hashes. These are CPU observations,
not hosted GPU or cross-runtime recovery results.

Reproduce the calculation without importing r0:

```python
import hashlib
import json
from collections import Counter
from pathlib import Path

p = Path("/tmp/r0-issue33-final")
q = Path("/tmp/r0-issue33-final-copy")
read = lambda f: json.loads(f.read_text())
events = lambda f: [json.loads(s) for s in f.read_text().splitlines()]
cases = [a for a in read(p / "attempts.json") if a["phase"] == "comparison"]
h = min(read(p / a["path"] / "supervision.json")["seconds"] for a in cases)
traces, targets, prefixes = [], 0, []
for a in cases:
    e = events(p / a["path"] / "events.jsonl")
    d = [x for x in e if x["event"] == "delivered"]
    c = [x for x in e if x["event"] == "consumed"]
    u = [x for x in e if x["event"] == "update"]
    assert [(x["key"], x["exposure"]) for x in d] == [
        (x["key"], x["exposure"]) for x in c]
    traces.append([(x["key"], x["content"], x["exposure"]) for x in d])
    targets += sum(x["targets"] for x in c)
    s = read(p / a["path"] / "supervision.json")
    prefix = [x for x in u if x["monotonic"] <= s["started_monotonic"] + h]
    prefixes.append((a["condition"], a["repeat"], prefix[-1]["targets"]))
assert all(t == traces[0] for t in traces)
print(len(cases), targets, h, prefixes)
r = next(p.glob("*recovery*/recovery.json")).parent
for branch in ("baseline", "restart"):
    c = [x for x in events(r / branch / "events.jsonl") if x["event"] == "consumed"]
    print(branch, len(c), Counter(x["exposure"] for x in c))
charge = read(p / "report.json")["seconds"] + sum(
    read(f)["seconds"] for f in p.glob("transfers/*/worker/supervision.json"))
assert read(q / "budget-custody.json")["charged_seconds"] == charge
print("charged", charge, "physical updates", read(r / "budget.json")["updates"])
receipts = read(q / "transfer-receipt.json")["sha256"]
assert all(hashlib.sha256((q / name).read_bytes()).hexdigest() == sha
           for name, sha in receipts.items())
print("copied files checked", len(receipts))
```
