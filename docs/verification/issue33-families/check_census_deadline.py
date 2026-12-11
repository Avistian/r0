"""Exercise the total-budget boundary before profiling without generating a dataset."""

import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

root = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location(
    "family_census", root / "scripts/profile_family_supply.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@dataclass
class Request:
    start: int = 0


def sample(request):
    return dict(
        task_id=request.start,
        producer_including_validation=0.1,
        caller_validation_replay=0.1,
        hash=0.1,
        episode=0.1,
        task_hash="fixture",
        episode_hash="fixture",
    )


with TemporaryDirectory() as temporary:
    output = Path(temporary) / "out"
    with (
        patch(
            "sys.argv", ["census", "--out", str(output), "--revision", "fixture", "--seconds", "1"]
        ),
        patch.object(module, "workload", return_value=[("fixture", Request(), True)]),
        patch.object(module, "sample", side_effect=sample),
        patch.object(module, "runtime_digest", return_value="fixture"),
        patch.object(module.time, "monotonic", side_effect=[0, 0, 0, 0, 2, 2]),
    ):
        module.main()
    row = json.loads((output / "report.json").read_text())["cases"][0]
    assert row["status"] == "PASS"
    assert row["profile_status"] == "ERROR"
    assert row["profile_error_type"] == "TimeoutError"
    assert row["profile_self_top"] == []
    assert [s["task_id"] for s in row["samples"]] == [0, 10000, 20000]
    print("PASS: successful samples and pre-profile deadline failure retained")
