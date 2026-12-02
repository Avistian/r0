"""Join every frozen corpus request to generation and offline-baseline terminal states."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def metric_summary(rows, model, metric):
    available = [r.get("models", {}).get(model, {}) for r in rows]
    values = [
        float(item[metric])
        for item in available
        if item.get("status") == "available" and item.get(metric) is not None
    ]
    return {
        f"{model}_model_available": sum(v.get("status") == "available" for v in available),
        f"{model}_metric_defined": len(values),
        f"{model}_metric_undefined": len(rows) - len(values),
        f"{model}_metric_median": float(np.median(values)) if values else None,
        f"{model}_metric_min": min(values) if values else None,
        f"{model}_metric_max": max(values) if values else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--readiness", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = read(args.corpus / "request.json")
    generation = read(args.corpus / "generation.json")["states"]
    readiness = read(args.readiness / "summary.json")
    baseline_request = read(args.readiness / "request.json")
    if [r["id"] for r in manifest["tasks"]] != [r["id"] for r in baseline_request["tasks"]]:
        raise ValueError("corpus and baseline request identities differ")
    groups = defaultdict(list)
    reports = {}
    for entry in manifest["tasks"]:
        path = args.readiness / "tasks" / (entry["id"] + ".json")
        report = read(path) if path.exists() else {"status": "PENDING"}
        reports[entry["id"]] = report
        depth = entry["depth"] if entry["family"] in ("direct", "oblivious", "fitted") else None
        width = entry["hidden_width"] if entry["family"] == "network" else None
        key = (
            entry["family"],
            entry["task_type"],
            entry["regime"],
            entry["features"],
            depth,
            width,
        )
        groups[key].append((entry, report, generation.get(entry["id"], {"status": "PENDING"})))
    rows = []
    for key, items in sorted(groups.items()):
        row = dict(
            zip(
                ("family", "task_type", "regime", "features", "depth", "hidden_width"),
                key,
                strict=True,
            )
        )
        row.update(requested=len(items))
        for state in ("SAVED", "FAILED", "PENDING"):
            row["generation_" + state.lower()] = sum(g["status"] == state for _, _, g in items)
        for state in ("REPORTED", "FAILED", "PENDING"):
            row["report_" + state.lower()] = sum(r["status"] == state for _, r, _ in items)
        metric = "r2" if key[1] == "regression" else "auroc"
        row["metric"] = metric
        for model in ("linear", "lightgbm"):
            row.update(metric_summary([r for _, r, _ in items], model, metric))
        rows.append(row)
    for family in sorted({r["family"] for r in rows}):
        selected = [r for r in rows if r["family"] == family]
        with (args.out / (family + "-strata.csv")).open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(selected)
        chosen = [e for e in manifest["tasks"] if e["family"] == family]
        with (args.out / (family + "-requests.csv")).open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(chosen[0]))
            writer.writeheader()
            writer.writerows(chosen)
    parameters = {}
    for report in reports.values():
        for model, item in report.get("models", {}).items():
            parameters.setdefault(report["task_type"] + "/" + model, item["parameters"])
    bindings = {
        "corpus_source": manifest["source"],
        "corpus_driver_sha256": manifest["driver_sha256"],
        "corpus_request_sha256": hashlib.sha256(
            (args.corpus / "request.json").read_bytes()
        ).hexdigest(),
        "generation_sha256": hashlib.sha256(
            (args.corpus / "generation.json").read_bytes()
        ).hexdigest(),
        "readiness_source": readiness["source"],
        "readiness_verifier_sha256": readiness["verifier_sha256"],
        "readiness_summary_sha256": hashlib.sha256(
            (args.readiness / "summary.json").read_bytes()
        ).hexdigest(),
        "summarizer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    write(args.out / "bindings.json", bindings)
    write(args.out / "baseline-parameters.json", parameters)
    report = {
        "corpus": manifest["corpus"],
        "requested": len(manifest["tasks"]),
        "counts": manifest["counts"],
        "generation_states": dict(Counter(g["status"] for g in generation.values())),
        "report_states": dict(Counter(r["status"] for r in reports.values())),
        "gallery": readiness["gallery"],
        "backend_versions": readiness["versions"],
        "baseline_protocol": {
            k: baseline_request[k] for k in ("seed", "train_rows", "holdout_rows")
        },
        "strata": len(rows),
        "training_consumed": 0,
        "selection_applied": False,
        "source_equivalence": "NOT_VERIFIED",
        "native_generator_correctness": "NOT_ASSESSED",
        "downstream_benefit": "NOT_MEASURED",
        "timing_context": "Concurrent repository tests; not uncontended throughput",
    }
    write(args.out / "summary.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
