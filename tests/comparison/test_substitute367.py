"""Plan-only substitution from pinned schedule receipts and tiny synthetic ledgers."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

Doc = dict[str, Any]


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def write(path: Path, value: Doc) -> str:
    raw = json.dumps(value, sort_keys=True)
    path.write_text(raw)
    return digest(raw)


def schedule(root: Path, arm: str, family: str, *, short: bool = False) -> Doc:
    folder = root / arm
    folder.mkdir()
    (folder / "ready").mkdir()
    rows: list[Doc] = []
    for slot in range(4):
        uid = f"{arm}-{slot}"
        rows.append(
            dict(
                attempted=True,
                accepted=True,
                selected=True,
                failure=None,
                identity=digest(uid),
                slot=slot,
                decision="scheduled",
                family=family,
                task_type="binary",
                classes=2,
                task="classification",
                active=7 if short and slot > 0 else 8,
                shape="ordinary",
                source_sha256=digest(uid + "source"),
                sha256=digest(uid + "payload"),
                size=10,
                block=86,
                address=12000 + slot,
                operation="control",
            )
        )
    records = [
        *rows,
        dict(
            attempted=True,
            accepted=False,
            selected=False,
            slot=None,
            decision="refused",
            failure="quality",
            family=family,
        ),
    ]
    raw = "".join(json.dumps(r) + "\n" for r in records)
    (folder / "selection.jsonl").write_text(raw)
    body = dict(
        recipe=digest(arm),
        tasks=[
            dict(identity=r["identity"], stratum=family, size=r["size"], sha256=r["sha256"])
            for r in rows
        ],
    )
    common = dict(
        identity=digest(json.dumps(body, sort_keys=True)),
        plan=digest(arm + "plan"),
        ledger=digest(raw),
    )
    pin = write(folder / "ready/schedule.json", dict(**body, **common))
    published = dict(
        version="pilot-367-schedule-v1",
        status="READY",
        arm=arm,
        seed=36701,
        tasks=4,
        examples=4096,
        attempts=5,
        refused=1,
        prep_seconds=5,
        assembly_seconds=1,
        decisions=dict(scheduled=4, refused=1),
        payload_bytes=40,
        schedule=pin,
        recipe=body["recipe"],
        **common,
    )
    return dict(
        published=arm + "/published.json",
        published_sha256=write(folder / "published.json", published),
        family=family,
        mechanism=digest(arm + "mechanism"),
        sampling_law=digest("shared"),
    )


def fixture(root: Path, *, short: bool = False) -> Doc:
    return dict(
        reference=schedule(root, "native", "graph-augmented"),
        donor=schedule(root, "history", "periodic", short=short),
        component="topology-functions",
        factor="mechanism",
        mass="1/2",
        settings_sha256=digest("fixed-settings"),
        challenges=[
            dict(role=role, family=family, source_sha256=digest(role))
            for role, family in [
                ("familiar", "graph-augmented"),
                ("held_out", "quadratic"),
                ("independent", "independent-synthetic"),
            ]
        ],
    )


def run(root: Path, plan: Doc) -> Doc:
    path = root / "plan.json"
    out = root / "result.json"
    pin = write(path, plan)
    cli = Path(__file__).resolve().parents[2] / "scripts/mixture367/substitute.py"
    process = subprocess.run(
        [sys.executable, str(cli), str(path), "--sha256", pin, "--out", str(out)],
        capture_output=True,
        text=True,
    )
    assert out.exists(), process.stderr
    result = json.loads(out.read_bytes())
    assert process.returncode == (2 if result["status"] == "INVALID" else 0)
    assert result["launch_authorized"] is False
    return result


def test_exact_mass_preserves_shared_order_and_discloses_displaced_ids(tmp_path: Path) -> None:
    report = run(tmp_path, fixture(tmp_path))
    assert report["status"] == "PLAN_ONLY"
    assert report["displaced"] == {"graph-augmented": 2}
    assert report["proposed"] == {"graph-augmented": 2, "periodic": 2}
    assert report["reference"]["refused"] == report["donor"]["refused"] == 1
    assert report["query_targets"] == 4096
    assert report["holdouts"] == ["quadratic"]
    assert len({r["insert"]["identity"] for r in report["changes"]}) == 2
    for change in report["changes"]:
        assert change["remove"]["identity"] == digest(f"native-{change['slot']}")
        assert change["remove"]["active"] == change["insert"]["active"] == 8


def test_shortage_holds_without_borrowing_an_unmatched_width(tmp_path: Path) -> None:
    result = run(tmp_path, fixture(tmp_path, short=True))
    assert result["status"] == "HOLD"
    assert result["matched"] == 1
    assert result["required"] == 2
    assert not result["changes"]


@pytest.mark.parametrize(
    "change", ["mass", "exposure", "source", "two-factors", "ledger", "schedule"]
)
def test_one_factor_and_split_integrity(tmp_path: Path, change: str) -> None:
    plan = fixture(tmp_path)
    if change == "mass":
        plan["mass"] = "1/3"
    elif change == "exposure":
        plan["challenges"][1]["family"] = "periodic"
    elif change == "source":
        plan["challenges"][2]["source_sha256"] = digest("native-0source")
    elif change == "two-factors":
        plan["donor"]["sampling_law"] = digest("different")
    elif change == "ledger":
        (tmp_path / "history/selection.jsonl").write_text("{}\n")
    else:
        (tmp_path / "native/ready/schedule.json").write_text("{}")
    assert run(tmp_path, plan)["status"] == "INVALID"


def test_task_shape_requires_distinct_predeclared_exposure_groups(tmp_path: Path) -> None:
    plan = fixture(tmp_path, short=True)
    plan["component"] = "task-shape"
    plan["factor"] = "sampling_law"
    plan["donor"]["mechanism"] = plan["reference"]["mechanism"]
    plan["donor"]["sampling_law"] = digest("alternate-width")
    plan["reference"]["shape_filter"] = {"shape": "ordinary", "active": 8}
    plan["donor"]["shape_filter"] = {"shape": "ordinary", "active": 7}
    result = run(tmp_path, plan)
    assert result["status"] == "PLAN_ONLY"
    assert result["changed_feature_cells"] == -8192
    assert all(r["insert"]["active"] == 7 for r in result["changes"])


def test_failed_donor_sources_are_disjoint_from_challenge_panel(tmp_path: Path) -> None:
    plan = fixture(tmp_path)
    manifest = tmp_path / "history/published.json"
    raw = (tmp_path / "history/selection.jsonl").read_text().splitlines()
    failure = json.loads(raw[-1])
    failure["source_sha256"] = plan["challenges"][1]["source_sha256"]
    raw[-1] = json.dumps(failure)
    text = "\n".join(raw) + "\n"
    (tmp_path / "history/selection.jsonl").write_text(text)
    schedule = tmp_path / "history/ready/schedule.json"
    body = json.loads(schedule.read_bytes())
    body["ledger"] = digest(text)
    published = json.loads(manifest.read_bytes())
    published.update(ledger=body["ledger"], schedule=write(schedule, body))
    plan["donor"]["published_sha256"] = write(manifest, published)
    assert run(tmp_path, plan)["status"] == "INVALID"
