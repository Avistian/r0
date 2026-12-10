"""The training CLI consumes the shared generator without notebook-only sampling."""

import json
from io import StringIO
from pathlib import Path

from r0.modules.cli import run


def test_generated_training_records_request_and_resumable_consumption(tmp_path: Path) -> None:
    document = {
        "version": 1,
        "mode": "train",
        "training": {"max_steps": 1, "max_wall_minutes": 1, "tracking": "disabled"},
        "model": {"max_queries": 8},
        "sources": [
            {
                "recipe": {
                    "rows": 16,
                    "context_rows": 8,
                    "features": 2,
                    "signal_features": 2,
                    "active_features": 1,
                    "noise_ratio": 0.1,
                },
                "seed": 31,
                "count": 2,
                "max_seconds": 30,
                "max_bytes": 1000000,
            }
        ],
    }
    config = tmp_path / "generated.json"
    config.write_text(json.dumps(document))
    stdout, stderr = StringIO(), StringIO()
    run(
        ["train", "--config", str(config), "--out", str(tmp_path / "out")],
        stdout=stdout,
        stderr=stderr,
    )
    report = json.loads(stdout.getvalue())
    assert report["tasks"] == 1
    assert report["examples"] == 8
    assert report["status"] == "PASS"
