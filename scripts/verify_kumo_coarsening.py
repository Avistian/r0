"""Independent scalar checks of finite coarsening controls, without learner fitting."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from r0.modules import priors as p
from r0.modules.priors.lib.kumo_coarsening import apply_kumo_coarsening


def main(out: Path):
    out.mkdir(parents=True, exist_ok=False)
    x = torch.arange(16, dtype=torch.float64)[:, None]
    results = []
    for levels in range(2, 9):
        for mode in ("equal-frequency", "fixed-step"):
            plan = p.KumoCoarseningPlan(
                2,
                (1.0, 1.0),
                (levels,),
                float(mode == "equal-frequency"),
                "context",
                "support-span-nearest-even-clipped",
            )
            value, fit = apply_kumo_coarsening(
                plan, x, torch.arange(8), (), rng=np.random.default_rng(3), limits=p.CausalLimits()
            )
            wanted = [
                sum(v >= 7 * j / levels for j in range(1, levels))
                if mode == "equal-frequency"
                else round(min(v, 7) / 7 * (levels - 1)) / (levels - 1) * 7
                for v in range(16)
            ]
            error = max(abs(a - b) for a, b in zip(value[:, 0].tolist(), wanted, strict=True))
            assert error < 1e-14
            results.append(dict(levels=levels, mode=mode, max_error=error, fit=fit))
    summary = dict(
        cases=len(results),
        status="PASS",
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope=(
            "14 finite scalar linear-order/rounding checks; "
            "source calibration-law equivalence not assessed"
        ),
    )
    (out / "cases.json").write_text(json.dumps(results, indent=2) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
