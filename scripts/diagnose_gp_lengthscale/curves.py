"""Optional public learning-curve follow-up on an explicit eight-case saved subset."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from r0.modules import generation as g


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not hasattr(g, "probe_learning_curve"):
        parser.error("requires the public learning-curve API from PR168")
    request = json.loads((args.study / "request.json").read_text())
    entries = [
        e
        for e in request["cases"]
        if e["dimension"] == 32 and e["noise_ratio"] == 0 and e["seed_index"] < 2
    ]
    if len(entries) != 8:
        parser.error("expected all four scales for the first two 32-feature noiseless seeds")
    args.out.mkdir(parents=True, exist_ok=False)
    protocol = g.LearningCurveProtocol(train_sizes=(32, 128), validation_rows=64, repeats=3)
    write(
        args.out / "request.json",
        {
            "ids": [e["id"] for e in entries],
            "protocol": asdict(protocol),
            "study_request_sha256": hashlib.sha256(
                (args.study / "request.json").read_bytes()
            ).hexdigest(),
        },
    )
    results = []
    for entry in entries:
        path = args.study / entry["id"] / "task.zip"
        try:
            task = next(g.load_group(path))
            report = g.probe_learning_curve(task, protocol)
            result = {
                "id": entry["id"],
                "status": report["status"],
                "archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "report": report,
            }
        except Exception as error:
            result = {
                "id": entry["id"],
                "status": "failed",
                "error": f"{type(error).__name__}: {error}",
            }
        write(args.out / (entry["id"] + ".json"), result)
        results.append(result)
    source = Path(g.probe_learning_curve.__code__.co_filename)
    summary = {
        "requested": len(entries),
        "available": sum(r["status"] == "available" for r in results),
        "not_available": sum(r["status"] != "available" for r in results),
        "public_api_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "training_consumed": 0,
        "selection_applied": False,
        "downstream_benefit": "NOT_MEASURED",
    }
    write(args.out / "summary.json", summary)
    print(json.dumps(summary))
    return int(summary["not_available"] != 0)


if __name__ == "__main__":
    raise SystemExit(main())
