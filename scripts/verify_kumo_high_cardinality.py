"""Scalar positive integer/rank oracle for finite high-cardinality feature codes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from r0.modules import priors as p
from r0.modules.priors.lib.kumo_high_cardinality import apply_kumo_high_cardinality


def main(out: Path):
    out.mkdir(parents=True, exist_ok=False)
    results = []
    for rows, categories, exponent in (
        (201, 201, 1.0),
        (256, 201, 0.5),
        (512, 205, 2.0),
        (1024, 201, 1.5),
    ):
        x = torch.tensor([[float(i), float(-i), 0.0] for i in range(rows)], dtype=torch.float64)
        plan = p.KumoHighCardinalityPlan(
            2,
            (3,),
            (categories,),
            exponent,
            "population",
            "value-then-original-row-index",
            "one-per-category-plus-largest-remainder-power-law",
        )
        value, schema, receipt = apply_kumo_high_cardinality(
            plan,
            x,
            torch.arange(rows - 1),
            (),
            rng=np.random.default_rng(34),
            limits=p.CausalLimits(),
        )
        weights = [rank**-exponent for rank in range(1, categories + 1)]
        shares = [(rows - categories) * weight / sum(weights) for weight in weights]
        counts = [1 + int(share) for share in shares]
        leftover = rows - sum(counts)
        ranks = sorted(range(categories), key=lambda i: (-(shares[i] - int(shares[i])), i))
        for rank in ranks[:leftover]:
            counts[rank] += 1
        labels = [i for i, count in enumerate(counts) for _ in range(count)]
        for column in range(3):
            order = sorted(range(rows), key=lambda i: (float(x[i, column]), i))
            wanted = [0] * rows
            for row, label in zip(order, labels, strict=True):
                wanted[row] = label
            assert value[:, column].numpy().tolist() == wanted
            assert len(set(wanted)) == categories == len(schema[column].vocabulary)
        results.append(
            dict(
                rows=rows,
                categories=categories,
                exponent=exponent,
                fit_counts=counts,
                columns=3,
                exact=True,
                all_observed_categories_exceed_200=True,
                table_draw=receipt["table_draw"],
            )
        )
    summary = dict(
        cases=len(results),
        columns_checked=12,
        status="PASS",
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope="Finite integer-apportionment and rank oracle; source exponent law unknown",
    )
    (out / "cases.json").write_text(json.dumps(results, indent=2) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
