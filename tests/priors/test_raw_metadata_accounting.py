"""Public decoding preserves scalar admission outcomes and avoids per-number calls."""

import cProfile
import json
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

from r0.modules import priors as p


def test_numeric_raw_rows_do_not_recurse_per_number() -> None:
    weights = tuple(tuple((i + j) / 128 for j in range(64)) for i in range(64))
    profile = cProfile.Profile()
    with profile:
        decoded = p.frozen_function_from_dict(
            {"version": "frozen-linear-function-v1", "matrix": weights}
        )
    assert decoded == p.FrozenLinearFunction(weights)
    visits = sum(
        stat.callcount
        for stat in profile.getstats()
        if not isinstance(stat.code, str)
        and stat.code.co_filename.endswith("/function_metadata.py")
        and stat.code.co_name == "visit"
    )
    # The unmodified scalar decoder needs >4,096 visits for this public payload.
    assert visits < 100


def scalar_cases() -> list[tuple[str, dict[str, Any], p.CausalLimits]]:
    class FloatSubclass(float):
        pass

    numeric = [0.0, -0.0, 1, True, 5e-324, 1e300, -(2**100), False] * 4
    payloads: list[tuple[str, Any]] = [
        ("float-list", [float(i) for i in range(32)]),
        ("int-tuple", tuple(range(32))),
        ("bool-list", [True, False] * 16),
        ("numeric-list", numeric),
        ("numeric-tuple", tuple(numeric)),
        ("empty", []),
        ("nulls", [None] * 90),
        ("unicode", ["€" * 32, numeric]),
        ("late-invalid", [*numeric, complex(1, 2)]),
        ("early-invalid", [complex(1, 2), *numeric]),
        ("nested", [numeric, tuple(numeric), []]),
        ("alias", [numeric, numeric]),
        ("late-wide-array", [numeric, [None] * 90]),
        ("float-subclass", [*numeric, FloatSubclass(1.0)]),
        ("bad-key", {1: numeric}),
        ("nonfinite", [float("nan"), float("inf"), -float("inf")]),
    ]
    for depth in (21, 22, 23, 24, 25):
        nested: Any = numeric
        for _ in range(depth):
            nested = [nested]
        payloads.append((f"depth-{depth}", nested))
    caps = [
        p.CausalLimits(),
        *(p.CausalLimits(parameters=n, nodes=1) for n in (1, 2, 31, 32, 33, 64, 65)),
        *(
            p.CausalLimits(working_bytes=n)
            for n in (1, 31, 32, 63, 64, 127, 255, 511, 2047, 2281, 2282, 2283, 4095)
        ),
    ]
    return [
        (
            f"{name}-{index}",
            {"version": "frozen-linear-function-v1", "matrix": ((1.0,),), "extra": value},
            limits,
        )
        for name, value in payloads
        for index, limits in enumerate(caps)
    ]


def decode_outcome(payload: dict[str, Any], limits: p.CausalLimits) -> dict[str, Any]:
    try:
        result = p.frozen_function_from_dict(payload, limits=limits)
    except (ValueError, TypeError, OverflowError) as error:
        return {"error": type(error).__name__, "message": str(error)}
    return {"accepted": json.loads(json.dumps(asdict(result)))}


def test_public_decoder_matches_retained_scalar_admission_outcomes() -> None:
    expected: dict[str, Any] = {}
    for path in sorted(Path(__file__).with_name("raw_metadata_scalar_oracle").glob("*.json")):
        oracle = json.loads(path.read_text())
        assert oracle["source_commit"] == "660ee482"
        assert not expected.keys() & oracle["outcomes"].keys()
        expected.update(oracle["outcomes"])
    actual = {name: decode_outcome(payload, limits) for name, payload, limits in scalar_cases()}
    assert len(expected) == 441
    assert actual == expected


def test_mutated_numeric_alias_is_rechecked_on_every_decode() -> None:
    row: list[Any] = [1.0] * 16
    payload = {"version": "frozen-linear-function-v1", "matrix": [row, row]}
    first = p.frozen_function_from_dict(payload)
    row[-1] = complex(1, 2)
    assert decode_outcome(payload, p.CausalLimits()) == {
        "error": "ValueError",
        "message": "function payload must contain JSON primitives",
    }
    row[-1] = 2.0
    second = p.frozen_function_from_dict(payload)
    assert first != second
    assert second == p.FrozenLinearFunction((tuple(row), tuple(row)))


def test_every_numeric_row_position_is_checked() -> None:
    for index in range(32):
        row: list[Any] = [1.0] * 32
        row[index] = complex(1, 2)
        assert decode_outcome(
            {"version": "frozen-linear-function-v1", "matrix": [row]}, p.CausalLimits()
        ) == {"error": "ValueError", "message": "function payload must contain JSON primitives"}


def test_spoofed_container_keeps_scalar_budget_checks() -> None:
    class ContainerType(type):
        def __eq__(cls, other: object) -> bool:
            return other is list

    class Container(metaclass=ContainerType):
        def __len__(self) -> int:
            return 8

        def __iter__(self) -> Iterator[float]:
            return iter([1.0] * 32)

    payload = {"version": "frozen-linear-function-v1", "matrix": ((1.0,),), "extra": Container()}
    assert decode_outcome(payload, p.CausalLimits(parameters=16, nodes=1)) == {
        "error": "ValueError",
        "message": "function raw parameter or estimated storage limit exceeded",
    }


def test_rectangular_rows_charge_every_container_cell_and_depth() -> None:
    limits = p.CausalLimits(parameters=33, nodes=1)

    def decode(extra: Any) -> dict[str, Any]:
        return decode_outcome(
            {"version": "frozen-linear-function-v1", "matrix": ((1.0,),), "extra": extra},
            limits,
        )

    # Reaching the unknown-field check means admission completed. The
    # heterogeneous container form exercises the original scalar traversal.
    admitted = {"error": "ValueError", "message": "frozen function record contains unknown fields"}
    rows = [[1.0] * 4] * 8
    for matrix in (rows, tuple(map(tuple, rows)), tuple(rows)):
        # Ten enclosing nodes, 8 row containers and 32 numeric leaves.
        # With 542 nulls this exactly fills the 16*33 + 64*1 node budget.
        assert decode([None] * 542 + [matrix]) == admitted
        assert decode([None] * 543 + [matrix]) == {
            "error": "ValueError",
            "message": "function raw array limit exceeded",
        }
        nested: Any = matrix
        for _ in range(21):
            nested = [nested]
        assert decode(nested) == admitted
        assert decode([nested]) == {
            "error": "ValueError",
            "message": "function raw traversal limit exceeded",
        }
