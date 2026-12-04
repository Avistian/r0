"""Finite fresh-MLP activation catalog custody and save/online witness."""

import argparse
import hashlib
import json
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path

import torch
from dirichlet_catalog_walkthrough import request as base_request

from r0.modules import generation as g
from r0.modules import priors as p


def request():
    raw = json.loads(json.dumps(asdict(base_request())).replace("lin,quad", "mlp"))
    controls = json.loads(raw["construction"]["controls_json"])
    source = controls["source"]["request"]
    source["function_prior"]["functions"] = "mlp"
    source["categorical_policy"] = p.DirichletCatalogPolicy(
        3.0, 5.0, activation_concentration=7.0
    ).encode()
    raw["construction"]["controls_json"] = json.dumps(controls)
    raw["max_bytes"] = 128_000_000
    return g.request_from_dict(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    run = request()
    (args.out / "request.json").write_text(json.dumps(asdict(run), indent=2) + "\n")
    result = g.run_generation(run, args.out / "saved")
    assert result.completed == 4
    assert result.failed == 0
    saved = list(g.load_group(next((args.out / "saved").rglob("data-*.zip"))))
    rows = []
    with g.OnlineDatasetStream(run) as stream:
        for task in saved:
            item = next(stream)
            assert torch.equal(task.inputs, item.task.inputs)
            assert torch.equal(task.targets, item.task.targets)
            assert task.recipe_json == item.task.recipe_json
            record = json.loads(task.recipe_json)["recipe"]
            category = record["registry"]["decisions"]["categorical"]
            catalogs = []
            for i, pref in enumerate(category["preferences"]):
                name = pref["request"]["name"]
                if name not in ("act_type", "act_type_plain", "acts_torch"):
                    continue
                weights = pref["weights"]
                assert weights["version"] == "dirichlet-catalog-weights-v1"
                assert weights["concentration"] == 7.0
                masses = [Fraction(v) for v in weights["draws"]]
                total = sum(masses)
                selections = []
                for draw in category["draws"]:
                    if draw["preference"] != i:
                        continue
                    threshold = Fraction(draw["unit"]) * total
                    cumulative = Fraction(0)
                    wanted = None
                    for j, mass in enumerate(masses):
                        cumulative += mass
                        if threshold < cumulative:
                            wanted = j
                            break
                    assert wanted == draw["index"]
                    selections.append(
                        {"unit": draw["unit"], "index": wanted, "value": draw["value"]}
                    )
                assert selections
                catalogs.append(
                    {
                        "name": name,
                        "weights": weights,
                        "choices": pref["request"]["choices"],
                        "selections": selections,
                    }
                )
            assert any(c["name"] == "act_type" for c in catalogs)
            functions = [n["equation"]["function"] for n in record["recipe"]["nodes"]]
            versions = [f["version"] for f in functions]
            assert "frozen-mlp-function-v1" in versions
            rows.append(
                {
                    "task_id": item.task_id,
                    "activation_catalogs": catalogs,
                    "function_versions": versions,
                    "functions_sha256": hashlib.sha256(
                        json.dumps(functions, sort_keys=True).encode()
                    ).hexdigest(),
                }
            )
            stream.acknowledge(item.task_id, used_for_training=False)
    assert len({r["functions_sha256"] for r in rows}) == 4
    vectors = [
        next(c["weights"]["draws"] for c in r["activation_catalogs"] if c["name"] == "act_type")
        for r in rows
    ]
    assert len({tuple(v) for v in vectors}) == 4
    assert g.run_generation(run, args.out / "saved").attempted == 0
    report = {
        "version": "dirichlet-activation-witness-v1",
        "completed": 4,
        "saved_online": "EXACT",
        "resume_new_attempts": 0,
        "trained_tasks": 0,
        "tasks": rows,
        "scope": (
            "Actual fresh graph/MLP choices; independent exact-CDF reconstruction. "
            "Source concentrations and activation catalog coupling remain qualified."
        ),
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "tasks"}, indent=2))


if __name__ == "__main__":
    main()
