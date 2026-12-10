"""Training command uses the public bounded runner and reports actual disposition."""

import json
from io import StringIO
from pathlib import Path

from r0.modules.cli import run


def test_train_command_writes_inspectable_progress(tmp_path: Path) -> None:
    config = tmp_path / "train.json"
    config.write_text(
        json.dumps(
            {
                "version": 1,
                "mode": "train",
                "training": {
                    "seed": 32,
                    "max_steps": 2,
                    "max_wall_minutes": 1,
                    "tracking": "disabled",
                },
            }
        )
    )
    stdout, stderr = StringIO(), StringIO()
    run(
        ["train", "--config", str(config), "--out", str(tmp_path / "out")],
        stdout=stdout,
        stderr=stderr,
    )
    assert stderr.getvalue() == ""
    report = json.loads(stdout.getvalue())
    assert report["steps"] == 2
    assert report["budget"]["seconds"] >= report["supervision"]["seconds"]
