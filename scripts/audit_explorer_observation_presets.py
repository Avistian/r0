"""Generate every packaged observation request and inspect/reopen actual saved tasks."""

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from r0.modules.explorer import ExplorerSession


def audit(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    session = ExplorerSession(output / "archives")
    presets = session.request("request_presets", {})["presets"]
    reports: list[dict[str, Any]] = []
    for name, preset in presets.items():
        if preset["request"].get("observation") is None:
            continue
        started = time.monotonic()
        report: dict[str, Any] = {"name": name, "seed": 0, "task_id": 0}
        try:
            created = session.request(
                "generate_training",
                {"request_json": preset["request_json"], "seed": 0, "task_id": 0},
            )
            task = session.task
            assert task is not None
            assert task.observation_truth is not None
            rows = [int(task.context_indices[0]), int(task.query_indices[0])]
            view = session.request("observation_view", {"indices": rows})["observation_view"]
            assert view["rows"] == rows
            assert view["row_roles"] == ["context", "query"]
            assert view["learner_visible"]["context_targets"][1] is None
            assert view["clean_source"]["available"]
            assert task.missing_mask is not None
            assert view["mask"]["final_missing_cells"] == int(task.missing_mask.sum())
            assert view["mask"]["total_cells"] == task.inputs.numel()
            session.request("open", {"archive": created["archive"], "task_id": 0})
            reopened = session.task
            assert reopened is not None
            for field in ("inputs", "targets", "scores", "missing_mask"):
                torch.testing.assert_close(
                    getattr(reopened, field), getattr(task, field), rtol=0, atol=0, equal_nan=True
                )
            assert reopened.episode_id == task.episode_id
            assert reopened.recipe_json == task.recipe_json
            assert reopened.feature_schema == task.feature_schema
            assert (
                session.request("observation_view", {"indices": rows})["observation_view"] == view
            )
            report.update(
                status="PASS",
                episode_id=task.episode_id,
                archive=created["archive"],
                rows=rows,
                schema=view["schema"],
                mask={key: view["mask"][key] for key in ("final_missing_cells", "total_cells")},
                observation_version=view["provenance"]["observation_version"],
                stages=[stage["kind"] for stage in view["stages"]],
                intermediate_tables={
                    "available": view["intermediate_tables"]["available"],
                    "reason": view["intermediate_tables"].get("reason"),
                    "count": len(view["intermediate_tables"].get("tables", [])),
                },
            )
        except Exception as error:
            report.update(status="FAIL", error=f"{type(error).__name__}: {error}")
        report["seconds"] = round(time.monotonic() - started, 3)
        (output / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")
        reports.append({key: report[key] for key in ("name", "status", "seconds")})
        (output / "index.json").write_text(json.dumps(reports, indent=2) + "\n")
        print(json.dumps(report), flush=True)
    if any(report["status"] != "PASS" for report in reports):
        raise SystemExit("Observation preset audit has retained failures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    audit(parser.parse_args().out)
