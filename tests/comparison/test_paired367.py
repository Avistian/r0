"""Small score-only fixtures at the public #367 offline evidence CLI."""

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from statistics import fmean
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "docs/verification/issue366/search/robust/tabarena.csv"
Doc = dict[str, Any]


def write(path: Path, obj: Doc) -> str:
    raw = json.dumps(obj).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def run(root: Path, manifest: Doc) -> Doc:
    plan, out = root / "plan.json", root / "report.json"
    pin = write(plan, manifest)
    cli = ROOT / "scripts/mixture367/paired.py"
    result = subprocess.run(
        [sys.executable, str(cli), str(plan), "--sha256", pin, "--out", str(out)],
        capture_output=True,
        text=True,
    )
    assert out.exists(), result.stderr
    report = json.loads(out.read_bytes())
    assert result.returncode == (2 if report["status"] == "INVALID" else 0)
    assert not report["launch_authorized"]
    return report


def fixture(root: Path) -> Doc:
    manifest: Doc = dict(control="native", candidate="history", sources={}, seed=77, draws=500)
    packet: Doc = {}
    for phase, seed in (("S1", 36701), ("S2", 36702)):
        packet[phase] = {}
        for arm in ("native", "history"):
            rows: list[Doc] = []
            for fields in csv.DictReader(PANEL.read_text().splitlines()):
                spec = {k: int(v) for k, v in fields.items()}
                if spec["predictors"] > 256:
                    continue
                did = spec["did"]
                task = {2: "binary", 0: "regression"}.get(spec["classes"], "multiclass")
                total = 4096 if spec["rows"] >= 4096 else min(spec["rows"], 2560)
                context = 3072 if total == 4096 else total * 3 // 5
                manifest["sources"][str(did)] = f"{task}-{did % 2}"
                score = 0.5
                if arm == "history":
                    score += 0.1 if phase == "S1" else -0.1
                rows.append(
                    dict(
                        **spec,
                        task=task,
                        context=context,
                        queries=total - context,
                        metric="rmse" if task == "regression" else "brier",
                        missing=False,
                        source_sha256=digest(str(did)),
                        split_sha256=digest(f"split{did}"),
                        r0=1 - score,
                        simple=1.0,
                        boosted_tree=0.0,
                        status="SCORED",
                        skill=score,
                    )
                )
            run_id = f"{arm}-{phase}"
            result = dict(
                version="tabarena-v0.1-dev-367-v1",
                descriptors_sha256=hashlib.sha256(PANEL.read_bytes()).hexdigest(),
                target="target",
                model={"max_features": 512},
                device="cpu",
                step=2500,
                tasks=10000,
                examples=10240000,
                seed=367,
                training_seed=seed,
                training_config={"seed": seed, "learning_rate": 0.001},
                checkpoint_sha256=digest(run_id),
                weights_sha256=digest("w" + run_id),
                run_id=run_id,
                status="SCORED",
                refusals=[],
                datasets=rows,
                primary=fmean(r["skill"] for r in rows),
            )
            name = run_id + ".json"
            cost = dict(arm=arm, run_id=run_id, status="MEASURED", observed_usd=2)
            receipt = run_id + "-cost.json"
            packet[phase][arm] = dict(
                evaluation=name,
                evaluation_sha256=write(root / name, result),
                receipt=receipt,
                receipt_sha256=write(root / receipt, cost),
            )
    manifest.update(packet="packet.json", packet_sha256=write(root / "packet.json", packet))
    return manifest


def test_crossed_bootstrap_samples_whole_training_runs(tmp_path: Path) -> None:
    report = run(tmp_path, fixture(tmp_path))
    assert report["status"] == "DESCRIPTIVE"
    assert len(report["pairs"]) == 96
    assert report["pairs"][0]["loss_delta"] == pytest.approx(-0.1)
    assert report["pairs"][0]["skill_delta"] == pytest.approx(0.1)
    assert [s["primary"] for s in report["seeds"]] == pytest.approx([0.1, -0.1])
    assert report["uncertainty"]["source_families"] == 6
    assert report["uncertainty"]["primary"]["mean"] == pytest.approx(0)
    assert report["uncertainty"]["primary"]["percentiles"] == pytest.approx([-0.1, 0.1])


def rewrite(root: Path, manifest: Doc, packet: Doc) -> None:
    manifest["packet_sha256"] = write(root / "packet.json", packet)


def test_one_seed_cannot_borrow_untied_native_and_sources_move_together(tmp_path: Path) -> None:
    plan = fixture(tmp_path)
    packet = json.loads((tmp_path / "packet.json").read_bytes())
    del packet["S2"]["native"]
    for arm, entry in [*packet["S1"].items(), *packet["S2"].items()]:
        path = tmp_path / entry["evaluation"]
        report = json.loads(path.read_bytes())
        groups: dict[str, list[int]] = {}
        for i, row in enumerate(report["datasets"]):
            groups.setdefault(row["task"], []).append(i)
        for group in groups.values():
            for i, index in enumerate(group):
                row = report["datasets"][index]
                plan["sources"][str(row["did"])] = f"cluster-{i % 2}"
                if i == len(group) - 1:
                    row.update(simple=0, status="NONPOSITIVE_DENOMINATOR", skill=None)
                elif arm == "history":
                    row.update(skill=float(i % 2), r0=1.0 - i % 2)
        report["primary"] = fmean(
            fmean(
                r["skill"]
                for r in report["datasets"]
                if r["task"] == task and r["skill"] is not None
            )
            for task in groups
        )
        entry["evaluation_sha256"] = write(path, report)
    rewrite(tmp_path, plan, packet)
    result = run(tmp_path, plan)
    assert result["unmatched"] == [dict(seed=36702, available=["history"])]
    assert result["uncertainty"]["method"] == "source_only_fixed_seed"
    assert result["uncertainty"]["primary"]["percentiles"] == [-0.5, 0.5]
    assert sum(r["skill_delta"] is None for r in result["pairs"]) == 3
    assert result["seeds"][0]["scored"] == 45


@pytest.mark.parametrize("change", ["split", "tamper", "baseline", "duplicate", "seed", "refusal"])
def test_changed_pairing_or_incomplete_runs(tmp_path: Path, change: str) -> None:
    plan = fixture(tmp_path)
    packet = json.loads((tmp_path / "packet.json").read_bytes())
    entry = packet["S2"]["history"]
    path = tmp_path / entry["evaluation"]
    report = json.loads(path.read_bytes())
    row = report["datasets"][0]
    if change == "refusal":
        report.update(
            status="INCOMPLETE",
            primary=None,
            refusals=[dict(did=row["did"], reason="fixture refusal")],
        )
        report["datasets"].pop(0)
    elif change == "split":
        row["split_sha256"] = digest("different")
    elif change == "baseline":
        row["simple"] = 2.0
    elif change == "duplicate":
        report["datasets"].append(row)
    elif change == "seed":
        report["training_seed"] = 36701
    else:
        report["run_id"] = "changed"
    sha = write(path, report)
    if change != "tamper":
        entry["evaluation_sha256"] = sha
    rewrite(tmp_path, plan, packet)
    result = run(tmp_path, plan)
    if change == "refusal":
        assert result["status"] == "INCOMPLETE"
        assert result["runs"][-1]["refusals"][0]["did"] == row["did"]
        assert result["uncertainty"] is None
        assert len(result["pairs"]) == 95
    else:
        assert result["status"] == "INVALID"


def test_repeated_source_bytes_cannot_be_split_across_source_families(tmp_path: Path) -> None:
    plan = fixture(tmp_path)
    packet = json.loads((tmp_path / "packet.json").read_bytes())
    for seed in packet.values():
        for entry in seed.values():
            path = tmp_path / entry["evaluation"]
            report = json.loads(path.read_bytes())
            first, second = report["datasets"][:2]
            second["source_sha256"] = first["source_sha256"]
            plan["sources"][str(second["did"])] = "unrelated-source"
            entry["evaluation_sha256"] = write(path, report)
    rewrite(tmp_path, plan, packet)
    assert run(tmp_path, plan)["status"] == "INVALID"
