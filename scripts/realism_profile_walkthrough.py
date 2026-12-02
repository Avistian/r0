"""Compile declared LOW/MILD/HARD supports, retaining controls and real delivery."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from r0.modules import generation as g
from r0.modules import priors as p


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    profiles = p.RealismProfiles(
        *(
            p.RealismProfile(
                name,
                missing_rate=(0.0, cap / 10),
                tail_scale=(0.0, cap / 5),
                confounding=(0.0, cap / 5),
                shortcut_fraction=(0.0, cap / 3),
                shortcut_strength=(0.0, cap / 2),
                shift=(0.0, cap),
            )
            for name, cap in (("LOW", 0.1), ("MILD", 0.5), ("HARD", 1.0))
        )
    )
    layout = p.RealismLayout(
        columns=(0, 1),
        shortcut_columns=(2,),
        student_df=3.0,
        query_multiplier=-0.5,
        shortcut_noise=0.1,
    )
    root = Path(__file__).resolve().parents[1]
    template = json.loads((root / "configs/generation/subgroup-observations-cpu.json").read_text())
    rows = []
    for profile in (profiles.low, profiles.mild, profiles.hard):
        sequence, receipt = p.realize_realism_profile(profile, layout, seed=19, batch_index=0)
        assert p.validate_realism_realization(receipt) == sequence
        concrete = json.loads(json.dumps(template))
        concrete["observation"]["sequence"] = receipt["sequence"]
        concrete["count"] = 1
        request = g.request_from_dict(concrete)
        folder = args.out / profile.name
        run = g.run_generation(request, folder)
        assert run.completed == 1
        task = next(g.load_group(next(folder.rglob("data-*.zip"))))
        p.validate_observation_sequence(task)
        with g.OnlineDatasetStream(request) as stream:
            item = next(stream)
            torch.testing.assert_close(
                item.task.inputs, task.inputs, rtol=0, atol=0, equal_nan=True
            )
            torch.testing.assert_close(item.task.targets, task.targets, rtol=0, atol=0)
            assert item.task.recipe_json == task.recipe_json
            stream.acknowledge(item.task_id, used_for_training=False)
        assert g.run_generation(request, folder).attempted == 0
        (args.out / (profile.name.lower() + ".json")).write_text(
            json.dumps(concrete, indent=2) + "\n"
        )
        rows.append(
            {
                "profile": profile.name,
                "receipt": receipt,
                "saved_online": "PASS",
                "resume": "PASS",
                "valid_weak_tasks": "RETAINED",
            }
        )
    for row in rows:
        name = "profile-" + row["profile"].lower() + ".json"
        (args.out / name).write_text(json.dumps(row.pop("receipt"), indent=2) + "\n")
        row["receipt_file"] = name
    report = {
        "profiles": asdict(profiles),
        "layout": asdict(layout),
        "delivery": rows,
        "source_defaults": "UNDISCLOSED; all numeric ranges in this example are authored",
        "difficulty_ordering": "NOT_MEASURED",
        "trained": 0,
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("3 named profile compile/replay/archive/online/resume cases passed")


if __name__ == "__main__":
    main()
