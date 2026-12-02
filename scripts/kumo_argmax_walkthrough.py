"""Actual stage/type converter gate fixtures with retained decisions and save/online identity."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from dirichlet_catalog_walkthrough import request as base_request

from r0.modules import generation as g
from r0.modules import priors as p


def request(stage, classes):
    raw = asdict(base_request())
    controls = json.loads(raw["construction"]["controls_json"])
    source = controls["source"]["request"]
    source["target_vocabulary"] = [str(i) for i in range(classes)]
    source["converter_prior"]["modes"] = ["softmax_id"]
    source["converter_prior"]["version"] = p.kumo_categorical_converter_prior(
        p.CategoricalConverterPrior(), stage=stage
    ).version
    raw["construction"]["controls_json"] = json.dumps(controls)
    raw["recipe"]["task_type"] = (
        "regression" if classes == 0 else "binary" if classes == 2 else "multiclass"
    )
    raw["recipe"]["classes"] = classes
    return g.request_from_dict(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cells = []
    for stage in (1, 2, 3):
        for classes in (0, 2, 3):
            root = args.out / f"stage{stage}-classes{classes}"
            root.mkdir()
            run = request(stage, classes)
            (root / "request.json").write_text(json.dumps(asdict(run), indent=2) + "\n")
            result = g.run_generation(run, root / "saved")
            assert result.completed == 4
            assert result.failed == 0
            saved = list(g.load_group(next((root / "saved").rglob("data-*.zip"))))
            rows = []
            with g.OnlineDatasetStream(run) as stream:
                for task in saved:
                    item = next(stream)
                    assert torch.equal(task.inputs, item.task.inputs)
                    assert torch.equal(task.targets, item.task.targets)
                    assert task.recipe_json == item.task.recipe_json
                    record = json.loads(task.recipe_json)["recipe"]
                    draws = record["registry"]["decisions"]["numerical"]["draws"]
                    gates = [
                        d for d in draws if d["request"]["name"].startswith("kumo_argmax_gate_")
                    ]
                    converters = [c for n in record["recipe"]["nodes"] for c in n["converters"]]
                    active = sum(
                        c["version"] == "categorical-converter-source-argmax-v1" for c in converters
                    )
                    assert active == sum(d["values"][0] < 0.15 for d in gates)
                    if stage == 1:
                        assert not gates
                    else:
                        assert len(gates) == len(converters)
                    for d in gates:
                        assert d["values"][0] == d["units"][0]
                    target = record["recipe"]["target"]
                    target_active = classes > 0 and any(
                        c["name"] == target["capture"]
                        and c["version"] == "categorical-converter-source-argmax-v1"
                        for c in record["recipe"]["nodes"][target["node"]]["converters"]
                    )
                    if target_active:
                        assert task.probabilities is not None
                        assert torch.equal(
                            task.probabilities,
                            torch.nn.functional.one_hot(task.targets.to(torch.int64), classes).to(
                                task.inputs.dtype
                            ),
                        )
                    rows.append(
                        {
                            "task_id": item.task_id,
                            "gate_draws": gates,
                            "active_converters": active,
                            "target_argmax": target_active,
                        }
                    )
                    stream.acknowledge(item.task_id, used_for_training=False)
            assert g.run_generation(run, root / "saved").attempted == 0
            cell = {
                "stage": stage,
                "classes": classes,
                "completed": 4,
                "active_converters": sum(r["active_converters"] for r in rows),
                "tasks": rows,
                "saved_online": "EXACT",
                "resume_new_attempts": 0,
            }
            (args.out / f"stage{stage}-classes{classes}.json").write_text(
                json.dumps(cell, indent=2) + "\n"
            )
            cells.append({k: v for k, v in cell.items() if k != "tasks"})
    for stage in (2, 3):
        assert sum(c["active_converters"] for c in cells if c["stage"] == stage) > 0
    report = {
        "version": "kumo-argmax-gate-witness-v1",
        "completed": 36,
        "cells": cells,
        "trained_tasks": 0,
        "scope": (
            "Fixed stage/type fixture; gate frequency is not an estimate of .15. "
            "Caller converter catalogs and joint source profile remain qualified."
        ),
    }
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
