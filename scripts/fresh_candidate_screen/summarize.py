"""Whole-task candidate/control intervals under the predeclared diagnostic rule."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

MARGIN = 0.02
SEED = 2800099


def write(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")


def metrics(report):
    s = report["summary"]
    result = {}
    for learner in ("linear", "forest"):
        result[learner + "_gain_over_constant"] = (
            s["128"]["constant"]["mean_loss"] - s["128"][learner]["mean_loss"]
        )
        result[learner + "_context_gain"] = (
            s["8"][learner]["mean_loss"] - s["128"][learner]["mean_loss"]
        )
    result["forest_over_linear"] = s["128"]["linear"]["mean_loss"] - s["128"]["forest"]["mean_loss"]
    return result


def interval(values, control=None):
    rng = np.random.default_rng(SEED)
    x = np.asarray(values, dtype=np.float64)
    samples = x[rng.integers(len(x), size=(2000, len(x)))].mean(axis=1)
    observed = float(x.mean())
    if control is not None:
        y = np.asarray(control, dtype=np.float64)
        samples -= y[rng.integers(len(y), size=(2000, len(y)))].mean(axis=1)
        observed -= float(y.mean())
    low, high = np.quantile(samples, [0.025, 0.975])
    return dict(
        mean=observed,
        lower=float(low),
        upper=float(high),
        candidate_tasks=len(x),
        control_tasks=0 if control is None else len(control),
    )


def main(candidates: Path, controls: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((candidates / "manifest.json").read_text())
    control_manifest = json.loads((controls / "manifest.json").read_text())
    assert manifest["protocol"] == control_manifest["protocol"]
    control_summary = json.loads((controls / "summary.json").read_text())
    assert control_summary["status"] == "PASS"
    outcomes = json.loads((candidates / "outcomes.json").read_text())
    assert len(outcomes) == len(manifest["entries"]) == 540
    assert {o["status"] for o in outcomes} <= {"reported", "failed"}
    easy = {c["task_type"]: c for c in control_summary["cells"] if c["kind"] == "easy"}
    grouped = defaultdict(list)
    rows = defaultdict(list)
    for outcome in outcomes:
        key = (outcome["family"], outcome["task_type"], outcome["regime"])
        report = None
        value = {}
        if outcome["status"] == "reported":
            report = json.loads(
                (candidates / "curves" / f"{outcome['index']:03d}.json").read_text()
            )
            if report["status"] == "available":
                value = metrics(report)
        row = dict(
            index=outcome["index"],
            seed=outcome["seed"],
            task_id=outcome["task_id"],
            family=key[0],
            task_type=key[1],
            regime=key[2],
            status=outcome["status"],
            report_status=None if report is None else report["status"],
            phase=outcome["phase"],
            reason=outcome.get("reason"),
            **value,
        )
        rows[key[0]].append(row)
        grouped[key].append(row)
    cells = []
    for (family, task_type, regime), records in sorted(grouped.items()):
        valid = [r for r in records if r["report_status"] == "available"]
        complete = len(records) == len(valid) == 12
        estimates = {}
        excess = {}
        if valid:
            for name in metrics(json.loads((candidates / "curves" / "000.json").read_text())):
                values = [r[name] for r in valid]
                estimates[name] = interval(values)
                if name.endswith("context_gain") or name == "forest_over_linear":
                    excess[name] = interval(values, easy[task_type]["metrics"][name]["task_values"])
        learned = {
            learner: complete and estimates[learner + "_gain_over_constant"]["lower"] > MARGIN
            for learner in ("linear", "forest")
        }
        evidence = complete and (
            any(learned[m] and excess[m + "_context_gain"]["lower"] > MARGIN for m in learned)
            or learned["forest"]
            and excess["forest_over_linear"]["lower"] > MARGIN
        )
        label = (
            "nontrivial evidence under probes"
            if evidence
            else "learnable but no demonstrated excess"
            if any(learned.values())
            else "unresolved/invalid"
        )
        cells.append(
            dict(
                family=family,
                task_type=task_type,
                regime=regime,
                requested=len(records),
                reported=sum(r["status"] == "reported" for r in records),
                available=len(valid),
                failed=sum(r["status"] == "failed" for r in records),
                complete=complete,
                diagnostic=label,
                metrics=estimates,
                excess_over_easy=excess,
            )
        )
    for family, records in rows.items():
        columns = list(dict.fromkeys(k for r in records for k in r))
        with (out / f"tasks-{family}.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(records)
    control_rows = [
        dict(task_type=kind, metric=name, index=i, value=v)
        for kind, c in easy.items()
        for name, metric in c["metrics"].items()
        for i, v in enumerate(metric["task_values"])
    ]
    for kind in easy:
        for name in easy[kind]["metrics"]:
            with (out / f"controls-{kind}-{name}.csv").open("w") as f:
                writer = csv.DictWriter(f, fieldnames=list(control_rows[0]))
                writer.writeheader()
                writer.writerows(
                    r for r in control_rows if r["task_type"] == kind and r["metric"] == name
                )
    for family in rows:
        write(out / f"cells-{family}.json", [c for c in cells if c["family"] == family])
    write(
        out / "summary.json",
        dict(
            requested=len(outcomes),
            reported=sum(r["status"] == "reported" for r in outcomes),
            failed=sum(r["status"] == "failed" for r in outcomes),
            pending=0,
            cells=len(cells),
            diagnostics=dict(Counter(c["diagnostic"] for c in cells)),
            authored_diagnostics=dict(
                Counter(c["diagnostic"] for c in cells if c["family"] != "tabicl-mlp-reference")
            ),
            reference_diagnostics=[
                dict(
                    task_type=c["task_type"],
                    requested=c["requested"],
                    reported=c["reported"],
                    available=c["available"],
                    diagnostic=c["diagnostic"],
                )
                for c in cells
                if c["family"] == "tabicl-mlp-reference"
            ],
            margin=MARGIN,
            bootstrap=dict(
                replicates=2000,
                seed=SEED,
                unit="whole task",
                interval="percentile95",
                control_sampling="independent",
                multiplicity_adjustment="none; exploratory per-profile diagnostics",
            ),
            protocol=manifest["protocol"],
            control_status=control_summary["status"],
            source_files={
                str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (
                    candidates / "manifest.json",
                    candidates / "outcomes.json",
                    controls / "manifest.json",
                    controls / "summary.json",
                    Path(__file__),
                )
            },
            downstream_benefit="NOT_MEASURED",
            whole_catalog_acceptance="NOT_ASSESSED",
        ),
    )
    print(json.dumps(json.loads((out / "summary.json").read_text()), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main(args.candidates, args.controls, args.out)
