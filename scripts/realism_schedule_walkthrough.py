"""Retain distinct mixture/range curriculum controls and actual saved/online tasks."""

import argparse
import json
from pathlib import Path

import torch

from r0.modules import generation as g
from r0.modules import priors as p


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    low = p.RealismProfile(
        "LOW",
        missing_rate=(0.0, 0.0),
        tail_scale=(0.0, 0.0),
        confounding=(0.0, 0.0),
        shortcut_fraction=(0.0, 0.0),
        shortcut_strength=(0.0, 0.0),
        shift=(0.0, 0.0),
    )
    hard = p.RealismProfile(
        "HARD",
        missing_rate=(0.0, 0.1),
        tail_scale=(0.0, 0.2),
        confounding=(0.0, 0.2),
        shortcut_fraction=(0.0, 1.0),
        shortcut_strength=(0.0, 1.0),
        shift=(0.0, 1.0),
    )
    layout = p.RealismLayout(
        columns=(0, 1),
        shortcut_columns=(2,),
        student_df=3.0,
        query_multiplier=-0.5,
        shortcut_noise=0.1,
    )
    template = json.loads(
        (
            Path(__file__).resolve().parents[1] / "configs/generation/realism-hard-cpu.json"
        ).read_text()
    )
    rows = []
    for kind in ("linear", "cosine"):
        for coupling in ("range-interpolation", "profile-mixture"):
            name = kind + "-" + coupling
            schedule = p.RealismSchedule(low, hard, horizon=4, kind=kind, coupling=coupling)
            sequence, receipt = p.realize_realism_schedule(schedule, layout, seed=7, batch_index=1)
            assert p.validate_realism_schedule(receipt) == sequence
            config = json.loads(json.dumps(template))
            config["observation"]["sequence"] = receipt["realization"]["sequence"]
            request = g.request_from_dict(config)
            folder = args.out / name
            run = g.run_generation(request, folder)
            assert run.completed == 1
            task = next(g.load_group(next(folder.rglob("data-*.zip"))))
            with g.OnlineDatasetStream(request) as stream:
                item = next(stream)
                torch.testing.assert_close(
                    item.task.inputs, task.inputs, rtol=0, atol=0, equal_nan=True
                )
                torch.testing.assert_close(item.task.targets, task.targets, rtol=0, atol=0)
                assert item.task.recipe_json == task.recipe_json
                stream.acknowledge(item.task_id, used_for_training=False)
            assert g.run_generation(request, folder).attempted == 0
            (args.out / (name + ".json")).write_text(json.dumps(receipt, indent=2) + "\n")
            rows.append(
                {
                    "case": name,
                    "alpha": receipt["alpha"],
                    "identity": receipt["identity"],
                    "saved_online": "PASS",
                    "resume": "PASS",
                    "receipt_file": name + ".json",
                }
            )
    (args.out / "report.json").write_text(
        json.dumps(
            {
                "cases": rows,
                "source_defaults": "UNDISCLOSED",
                "training_consumption": "NOT_MEASURED",
                "trained": 0,
            },
            indent=2,
        )
        + "\n"
    )
    print("4 linear/cosine x mixture/range saved/online/resume cases passed")


if __name__ == "__main__":
    main()
