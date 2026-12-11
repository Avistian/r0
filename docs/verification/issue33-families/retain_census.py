"""Retain finite census receipts from the original reports without inventing failed samples."""

import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def retain(before, after, out):
    reports = [json.loads((p / "report.json").read_text()) for p in (before, after)]
    schedules = [json.loads((p / "schedule.json").read_text()) for p in (before, after)]
    assert schedules[0] == schedules[1]
    assert reports[0]["environment"]["repeats"] == 3
    assert all(r["status"] in ("PASS", "ERROR") for r in reports[0]["cases"])
    out.mkdir(parents=True, exist_ok=True)
    metadata = {"sources": []}
    for path, report in zip((before, after), reports, strict=True):
        metadata["sources"].append(
            dict(
                environment=report["environment"],
                seconds=report["seconds"],
                report_sha256=digest(path / "report.json"),
                schedule_sha256=digest(path / "schedule.json"),
            )
        )
    for index, (schedule, left, right) in enumerate(
        zip(schedules[0], reports[0]["cases"], reports[1]["cases"], strict=True)
    ):
        assert schedule["name"] == left["name"] == right["name"]
        row = dict(
            name=schedule["name"],
            profile_requested=schedule["profile"],
            request_sha256=hashlib.sha256(
                json.dumps(schedule["request"], sort_keys=True).encode()
            ).hexdigest(),
        )
        request = schedule["request"]
        if request["construction"] is not None:
            controls = json.loads(request["construction"]["controls_json"])
            shape = controls["shape"]
            row["configured_shape"] = dict(
                rows=shape["max_seq_len"],
                features=shape["min_features"],
                context_fraction=shape["min_train_size"],
            )
            assert shape["min_seq_len"] is None
            assert shape["min_features"] == shape["max_features"]
        else:
            recipe = request["recipe"]
            while isinstance(recipe.get("task"), dict):
                recipe = recipe["task"]
            features = recipe.get("features")
            if isinstance(features, dict):
                features = recipe["plan"]["input_width"]
            row["configured_shape"] = dict(
                rows=recipe["rows"], features=features, context_rows=recipe["context_rows"]
            )
        for variant, source in (("before", left), ("after", right)):
            if "profile_status" in source:
                samples = [dict(s) for s in source["samples"]]
                for sample in samples:
                    if sample["status"] == "PASS":
                        sample["generate"] = sample.pop("producer_including_validation")
                        sample["validate"] = sample.pop("caller_validation_replay")
                row[variant] = dict(
                    raw_case_status=source["status"],
                    samples=samples,
                    measurement_status=source["status"],
                    profile_status=source["profile_status"],
                    profile_self_top=source.get("profile_self_top", [])[:8],
                    profile_cumulative_top=source.get("profile_cumulative_top", [])[:5],
                )
                for key in ("profile_error_type", "profile_error"):
                    if key in source:
                        row[variant][key] = source[key]
                continue
            samples = []
            for repeat in range(3):
                sample = dict(task_id=schedule["request"]["start"] + repeat * 10000)
                if repeat < len(source["samples"]):
                    sample.update(source["samples"][repeat], status="PASS")
                elif repeat == len(source["samples"]):
                    sample.update(
                        status="ERROR",
                        error_type=source.get("error_type"),
                        error=source.get("error"),
                    )
                else:
                    sample.update(status="NOT_RUN_AFTER_FAILURE")
                samples.append(sample)
            complete = len(source["samples"]) == 3
            # The original harness entered profiling only after all three ordinary samples.
            profile_status = (
                "NOT_REQUESTED"
                if not schedule["profile"]
                else ("NOT_RUN_AFTER_FAILURE" if not complete else source["status"])
            )
            row[variant] = dict(
                raw_case_status=source["status"],
                samples=samples,
                measurement_status="PASS" if complete else "ERROR",
                profile_status=profile_status,
                profile_self_top=source.get("profile_self_top", [])[:8],
                profile_cumulative_top=source.get("profile_cumulative_top", [])[:5],
            )
            if complete and source["status"] == "ERROR":
                row[variant].update(
                    profile_error_type=source["error_type"], profile_error=source["error"]
                )
        (out / f"case-{index:03d}.json").write_text(json.dumps(row, indent=2) + "\n")
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    retain(args.before, args.after, args.out)
