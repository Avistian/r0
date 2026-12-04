"""Independent scalar equations and explicit vector conventions for all 27 ACT records."""

import argparse
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from r0.modules import priors as p


def definitions():
    # Explicit mathematical reference, evaluated with Python libm rather than
    # torch or any r0 activation/evaluation helper. Parameters are authored.
    return {
        "tanh": ((), math.tanh),
        "leaky_relu": ((("negative_slope", 0.2),), lambda x: x if x >= 0 else 0.2 * x),
        "elu": ((("alpha", 2.0),), lambda x: x if x >= 0 else 2 * math.expm1(x)),
        "identity": ((), lambda x: x),
        "selu": (
            (),
            lambda x: 1.0507009873554805 * (x if x >= 0 else 1.6732632423543772 * math.expm1(x)),
        ),
        "silu": ((), lambda x: x / (1 + math.exp(-x))),
        "relu": ((), lambda x: max(x, 0)),
        "softplus": ((("beta", 2.0),), lambda x: math.log1p(math.exp(2 * x)) / 2),
        "relu6": ((), lambda x: min(max(x, 0), 6)),
        "hardtanh": ((), lambda x: min(max(x, -1), 1)),
        "sign": ((), lambda x: 1 if x > 0 else -1 if x < 0 else 0),
        "gaussian_bump": ((), lambda x: math.exp(-x * x)),
        "exp": ((), math.exp),
        "sqrt_abs": ((), lambda x: math.sqrt(abs(x))),
        "interval_abs_le_1": ((), lambda x: int(abs(x) <= 1)),
        "sin": ((), math.sin),
        "square": ((), lambda x: x * x),
        "abs": ((), abs),
        "log": ((), math.log),
        "sigmoid": ((), lambda x: 1 / (1 + math.exp(-x))),
        "rank": ((), None),
        "power": ((("exponent", 3.0),), lambda x: x * x * x),
        "smooth_relu": ((("beta", 2.0),), lambda x: math.log1p(math.exp(2 * x)) / 2),
        "step": ((), lambda x: int(x > 0)),
        "modulo": ((("period", 2.5),), lambda x: x % 2.5),
        "heaviside": ((), lambda x: int(x > 0)),
        "gelu": ((), lambda x: 0.5 * x * (1 + math.erf(x / math.sqrt(2)))),
    }


def stable_row_rank(row):
    # Ordinal ranks: channel position breaks ties. This is not a fitted CDF.
    order = sorted(range(len(row)), key=lambda column: (row[column], column))
    ranks = [0] * len(row)
    for rank, column in enumerate(order):
        ranks[column] = rank
    return ranks


def check(kind, parameters, formula):
    rows = [[-2.0, -1.0, 0.0, 0.0, 1.0, 7.0], [1.0, -1.0, 0.5, 2.0, -2.0, 0.0]]
    if kind == "log":
        rows = [[0.125, 0.25, 0.5, 1.0, 2.0, 4.0], [4.0, 1.0, 0.25, 2.0, 0.5, 0.125]]
    expected = np.asarray(
        [stable_row_rank(row) for row in rows]
        if kind == "rank"
        else [[formula(x) for x in row] for row in rows],
        dtype=np.float64,
    )
    activation = p.CausalActivation(kind, parameters)
    dtype_checks = []
    for dtype, tolerance in ((torch.float64, 1e-12), (torch.float32, 2e-6)):
        inputs = torch.tensor(rows, dtype=dtype)
        actual = activation.apply(inputs)
        if actual.dtype != dtype or actual.shape != inputs.shape:
            raise AssertionError(f"{kind} changed dtype or shape")
        np.testing.assert_allclose(actual.numpy(), expected, rtol=tolerance, atol=tolerance)
        scalar = activation.apply(inputs.reshape(-1, 1))
        scalar_expected = (
            np.zeros((inputs.numel(), 1)) if kind == "rank" else expected.reshape(-1, 1)
        )
        if scalar.dtype != dtype or scalar.shape != scalar_expected.shape:
            raise AssertionError(f"{kind} changed scalar-column dtype or shape")
        np.testing.assert_allclose(scalar.numpy(), scalar_expected, rtol=tolerance, atol=tolerance)
        if not torch.equal(activation.apply(inputs.flip(0)), actual.flip(0)):
            raise AssertionError(f"{kind} changed under row permutation")
        if not torch.equal(torch.cat([activation.apply(row[None]) for row in inputs]), actual):
            raise AssertionError(f"{kind} changed under row chunking")
        dtype_checks.append(
            {
                "dtype": str(dtype),
                "rtol": tolerance,
                "atol": tolerance,
                "observed": actual.tolist(),
                "single_channel_observed": scalar.tolist(),
                "single_channel_expected": scalar_expected.tolist(),
                "max_absolute_error": float(np.max(np.abs(actual.numpy() - expected))),
            }
        )
    return {
        "id": f"ACT.{kind}",
        "activation": asdict(activation),
        "inputs": rows,
        "expected": expected.tolist(),
        "checks": dtype_checks,
        "row_permutation_and_chunking": "PASS",
        "component_numeric_status": "PASS",
        "paper_assembly_status": "NOT_ESTABLISHED",
    }


def guards():
    result = []
    cases = (
        ("identity", (), float("nan")),
        ("identity", (), float("inf")),
        ("log", (), 0.0),
        ("log", (), -1.0),
        ("exp", (), 1000.0),
        ("square", (), 1e308),
        ("power", (("exponent", 0.5),), -1.0),
    )
    for kind, parameters, value in cases:
        try:
            p.CausalActivation(kind, parameters).apply(torch.tensor([[value]], dtype=torch.float64))
        except ValueError as error:
            result.append(
                {
                    "kind": kind,
                    "input": repr(value),
                    "error_type": type(error).__name__,
                    "message": str(error),
                }
            )
        else:
            raise AssertionError(f"{kind} unexpectedly accepted {value}")
    positive = p.CausalActivation("power", (("exponent", 0.5),)).apply(
        torch.tensor([[4.0]], dtype=torch.float64)
    )
    if positive.item() != 2.0:
        raise AssertionError("fractional power must still accept its valid real domain")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    inventory = [
        row
        for path in sorted((root / "docs/research").glob("0028-source-options-*.json"))
        for row in json.loads(path.read_text())
        if row["id"].startswith("ACT.")
    ]
    reference = definitions()
    if {r["id"] for r in inventory} != {f"ACT.{name}" for name in reference} or len(
        inventory
    ) != 27:
        raise ValueError("ACT inventory differs; review missing or duplicate requirements")
    records = [check(name, *definition) for name, definition in reference.items()]
    files = []
    for start in range(0, len(records), 4):
        name = f"activation-cases-{start // 4 + 1:02d}.json"
        body = json.dumps(records[start : start + 4], indent=2, allow_nan=False) + "\n"
        (args.out / name).write_text(body)
        files.append({"path": name, "sha256": hashlib.sha256(body.encode()).hexdigest()})
    summary = {
        "version": "activation-inventory-numeric-witness-v1",
        "inventory_records": len(inventory),
        "numeric_checks": len(records) * 4,
        "files": files,
        "refusals": guards(),
        "source_sha256": hashlib.sha256(
            (root / "src/r0/modules/priors/lib/causal_activations.py").read_bytes()
        ).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "rank_semantics": "stable ordinal rank within each row, not a population CDF",
        "step_heaviside_at_zero": 0,
        "fractional_power_positive_control": {"exponent": 0.5, "input": 4, "observed": 2},
        "smooth_relu_semantics": "softplus with authored beta=2",
        "generator_assembly": "NOT_ESTABLISHED",
        "downstream_benefit": "NOT_MEASURED",
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "records": len(records),
                "numeric_checks": len(records) * 4,
                "refusals": len(summary["refusals"]),
            }
        )
    )


if __name__ == "__main__":
    main()
