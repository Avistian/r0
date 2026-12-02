"""Scalar geometry audit of retained reference refusals; never constructs tasks."""

import argparse
import json
from pathlib import Path

import numpy as np

from r0.modules import priors as p

parser = argparse.ArgumentParser(
    description="Reconstruct hyperprior geometry only; no task retries"
)
parser.add_argument("--candidates", type=Path, required=True)
out = parser.parse_args().candidates
records = []
for r in json.loads((out / "outcomes.json").read_text()):
    if r["family"] != "tabicl-mlp-reference":
        continue
    seed = r["seed"]
    group = p.sample_tabicl_group_prior(0, rng=np.random.default_rng([seed, 50]), is_causal=False)
    sub = p.sample_tabicl_subgroup(
        group, 0, rng=np.random.default_rng([seed, 51]), mechanism_policy="mlp"
    )
    hidden = int(sub.value("hidden_dim"))
    layers = int(sub.value("num_layers"))
    widths = (3,) + (hidden,) * layers + (1,)
    numbers = 0
    for i, output in enumerate(widths[1:]):
        incoming = sum(widths[: i + 1])
        numbers += (
            3 * (2 * incoming * output + output)
            + incoming * 3
            + 3
            + incoming * output
            + (i + 1) * output
        )
    draws = 32 + (len(widths) - 1) * (48 + 8 * len(widths))
    rawbytes = 1024 * draws + 512 * numbers + 2 * 1024**2
    parameters = 4 * numbers + 2 * (sum(widths) + 3)
    records.append(
        dict(
            causal_parameter_estimate=parameters,
            causal_parameter_limit=1000000,
            index=r["index"],
            seed=seed,
            task_type=r["task_type"],
            status=r["status"],
            hidden_dim=hidden,
            num_layers=layers,
            worst_case_numbers=numbers,
            worst_case_draws=draws,
            worst_case_raw_bytes=rawbytes,
            numbers_limit=1000000,
            raw_bytes_limit=256 * 1024**2,
            raw_gate_refuses=numbers > 1000000 or draws > 100000 or rawbytes > 256 * 1024**2,
            error=r.get("reason"),
        )
    )
assert sum(r["raw_gate_refuses"] for r in records) == 4
assert (
    sum(not r["raw_gate_refuses"] and r["causal_parameter_estimate"] > 1000000 for r in records)
    == 7
)
assert all(
    r["raw_gate_refuses"] == (r["error"] == "network raw construction worst-case limit exceeded")
    for r in records
)
(out / "reference-cap-audit.json").write_text(json.dumps(records, indent=2) + "\n")
print(
    [
        (r["seed"], r["hidden_dim"], r["num_layers"], r["worst_case_raw_bytes"])
        for r in records
        if r["raw_gate_refuses"]
    ]
)
