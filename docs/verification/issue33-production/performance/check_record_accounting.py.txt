"""Compare optimized metadata charges/errors with the retained implementation."""

import json
import subprocess
from dataclasses import dataclass
from typing import Any

from r0.modules import priors as p
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.record_cost_scope import record_costs

REFERENCE = "e0f564bbc50ee9dfeb4c9430c4390e339db85d52"
source = subprocess.check_output(
    ["git", "show", f"{REFERENCE}:src/r0/modules/priors/lib/joint_function_admission.py"], text=True
)
namespace: dict[str, Any] = {}
exec(compile(source, "reference/joint_function_admission.py", "exec"), namespace)
reference = namespace["function_record_cost"]


@dataclass(frozen=True)
class Frozen:
    é: object
    text: str = "μ-value"


@dataclass
class Mutable:
    value: object


def observed(function: Any, value: object, limits: p.CausalLimits) -> tuple[object, ...]:
    try:
        return ("value", *function(value, limits))
    except Exception as error:
        return (type(error).__name__, str(error))


shared = Frozen(tuple(float(i) for i in range(32)))
deep: object = shared
for _ in range(34):
    deep = (deep,)
cases = [
    shared,
    (shared, shared),
    (shared, Frozen(shared.é)),
    deep,
    (None,) * 100,
    Frozen([1.0]),
    Frozen("\ud800"),
    Mutable((1.0, 2.0)),
    ((), None, True, 1, 0.0, "é"),
]
checks = 0
for value in cases:
    for parameters in (1, 2, 8, 32, 64, 1000):
        for working in (1, 2, 7, 32, 64, 100, 256, 1024, 10000):
            for nodes in (1, 2):
                limits = p.CausalLimits(parameters=parameters, working_bytes=working, nodes=nodes)
                expected = observed(reference, value, limits)
                actual = observed(function_record_cost, value, limits)
                assert actual == expected, (value, limits, actual, expected)
                checks += 1


# A mutable child must invalidate reuse of its immutable ancestor across calls.
def changed(function: Any) -> list[tuple[object, ...]]:
    child = Mutable((1.0,))
    parent = Frozen(child)
    token = record_costs.set({})
    try:
        before = observed(function, parent, p.CausalLimits())
        child.value = (1.0,) * 40
        after = observed(function, parent, p.CausalLimits())
        return [before, after]
    finally:
        record_costs.reset(token)


assert changed(function_record_cost) == changed(reference)
print(
    json.dumps(
        {
            "status": "PASS",
            "reference": REFERENCE,
            "boundary_cases": checks,
            "mutable_ancestor_reuse": "PASS",
        },
        indent=2,
    )
)
