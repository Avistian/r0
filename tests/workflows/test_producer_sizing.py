"""Public CPU-only fixture checks for #367 supply sensitivity scenarios."""

import hashlib
import importlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))


def test_recorded_scaling_is_separate_from_ready_first_and_ideal() -> None:
    sizing = importlib.import_module("mixture367.producer_sizing")
    rows = sizing.calibration()
    assert [r["workers"] for r in rows] == [1, 2, 4, 8, 16]
    assert rows[0]["ordered_datasets_s"] == pytest.approx(0.1858178955174917)
    assert rows[0]["ready_first_datasets_s"] is None
    assert rows[1]["speedup_proxy"] == 2
    assert rows[3]["ready_first_datasets_s"] == pytest.approx(1.0550550195037143)
    assert rows[3]["ordered_wait_pct"] == pytest.approx(20.10125483049647)
    assert rows[4]["speedup_proxy"] == pytest.approx(0.9812354528789613 / 0.1858178955174917)


def test_six_size_parser_keeps_refusals_and_cold_time() -> None:
    sizing = importlib.import_module("mixture367.producer_sizing")
    source = Path("docs/verification/issue367/admission/results")

    pin = hashlib.sha256((source / "SHA256SUMS").read_bytes()).hexdigest()
    stats = sizing.census(source, pin)
    assert len(stats) == 12
    first = stats[0]
    assert first["rows"] == 4096
    assert first["features"] == 256
    assert first["limits"] == "default"
    assert first["admitted"] == 11
    assert first["refused"] == 37
    assert first["status"] == "HOLD"
    assert stats[3]["admitted"] == 0
    assert stats[3]["warm_rate"] is None
    assert stats[3]["cold_yield"] == 0
    assert stats[9]["other"] == 1
    assert stats[9]["cold_seconds"] > 120
    with pytest.raises(ValueError, match="changed evidence"):
        sizing.census(source, "0" * 64)


def test_known_batch_deficit_is_separate_from_ram_and_serialization() -> None:
    sizing = importlib.import_module("mixture367.producer_sizing")
    rows = [
        dict(
            family="analytic/linear",
            production_status="COMPLETED",
            production_peak_rss_bytes=100,
            production_table_s=2,
            production_process_s=10,
        ),
        dict(
            family="tree/direct",
            production_status="COMPLETED",
            production_peak_rss_bytes=200,
            production_table_s=6,
            production_process_s=10,
        ),
    ]
    stats = sizing.summarize(rows, 4096, 256, "production")
    assert stats["warm_rate"] == 0.25
    assert stats["cold_yield"] == 0.1
    settings = sizing.Settings(datasets=100, demand=2, stall=0, concurrent_fraction=1)
    scenarios = sizing.project(stats, settings)
    assert [r["workers"] for r in scenarios] == [1, 2, 4, 8, 16]
    two = scenarios[1]
    assert two["ideal_s"] == two["concurrent_s"] == 0.5
    assert not two["live_ok"]
    assert two["buffered_ok"]
    assert two["buffered_prefill"] == 76
    assert two["buffered_prep_s"] == 152
    assert two["upfront_prep_s"] == 200
    assert two["upfront_disk_bytes"] == 100 * two["table_bytes"]
    assert two["reader_bytes"] == 8 * two["table_bytes"]
    assert two["worker_bytes"] == 400
    assert two["upfront_cost"] > 0
    assert not sizing.project(stats, sizing.Settings(host_gib=0.01))[0]["upfront_ok"]
    assert not sizing.project(stats, sizing.Settings(read_mib_s=1))[0]["buffered_ok"]


def test_refusal_prevents_positive_capacity_decision() -> None:
    sizing = importlib.import_module("mixture367.producer_sizing")
    ok = dict(
        family="analytic/linear",
        production_status="COMPLETED",
        production_peak_rss_bytes=100,
        production_table_s=0.01,
        production_process_s=0.1,
    )
    failed = dict(
        ok,
        family="analytic/gp",
        production_status="TIMEOUT",
        production_table_s="",
        production_process_s=120,
    )
    partial = sizing.summarize([ok, failed], 4096, 256, "production")
    assert partial["cold_yield"] == pytest.approx(1 / 120.1)
    assert partial["blocked"] == "analytic/gp=TIMEOUT"
    for r in sizing.project(partial, sizing.Settings()):
        assert r["status"] == "HOLD"
        assert not any(r[m + "_ok"] for m in ("live", "upfront", "buffered"))
    empty = sizing.summarize([failed], 4096, 256, "production")
    for r in sizing.project(empty, sizing.Settings()):
        assert r["status"] == "HOLD"
        assert r["upfront_prep_s"] is None


def test_pinned_public_report_never_selects_another_family(tmp_path: Path) -> None:
    sizing = importlib.import_module("mixture367.producer_sizing")
    source = Path("docs/verification/issue367/admission/results")
    pin = hashlib.sha256((source / "SHA256SUMS").read_bytes()).hexdigest()
    dest = tmp_path / "report"
    sizing.write_report(source, pin, dest, sizing.Settings(), ["analytic/linear"])
    receipt = json.loads((dest / "scenario.json").read_bytes())
    assert receipt["families"] == ["analytic/linear"]
    assert receipt["version"] == "producer-sizing-367-v1"
    assert receipt["census_sha256"] == pin
    assert receipt["gpu_measurement"] == "NOT_MEASURED"
    assert len((dest / "4096x512.csv").read_text().splitlines()) == 11
    with pytest.raises(ValueError, match="catalog"):
        sizing.census(source, pin, ["fictional"])
    with pytest.raises(FileExistsError):
        sizing.write_report(source, pin, dest, sizing.Settings(), ["analytic/linear"])


def test_arm_supply_charges_surplus_rejects_and_serial_assembly(tmp_path: Path) -> None:
    sizing = importlib.import_module("mixture367.producer_sizing")
    blocks = [
        dict(
            arm="native",
            recipe="a" * 64,
            block=86 + i,
            status="READY",
            rows=4096,
            context=3072,
            proposals=1200,
            attempts=1200,
            accepted=800,
            selected=800,
            refused=400,
            seconds=1000,
        )
        for i in range(14)
    ]
    doc = dict(
        version="pilot-367-schedule-v1",
        arm="native",
        recipe="a" * 64,
        seed=36701,
        blocks=blocks,
        prep_seconds=14000,
        assembly_seconds=1000,
        attempts=16800,
        refused=5600,
        status="READY",
        tasks=10000,
        examples=10240000,
        decisions=dict(scheduled=10000, surplus=1200, refused=5600),
    )
    path = tmp_path / "published.json"
    path.write_text(json.dumps(doc))
    pin = hashlib.sha256(path.read_bytes()).hexdigest()
    result = sizing.arm_supply(path, pin, 2.0)
    assert result["surplus"] == 1200
    assert result["refused"] == 5600
    assert result["pilot_upfront_tables"] == 10000
    assert result["gpu_measurement"] == "NOT_MEASURED"
    one, two, four, eight, sixteen = result["scenarios"]
    assert one["tables_s"] == pytest.approx(10000 / 15000)
    assert one["fluid_buffer_tables"] == 6668
    assert not two["keeps_up_on_average"]
    assert four["keeps_up_on_average"]
    assert eight["seconds"] == 3000
    assert sixteen["seconds"] == 2000
    with pytest.raises(ValueError, match="changed evidence"):
        sizing.arm_supply(path, "0" * 64, 2.0)
    with pytest.raises(ValueError, match="rate"):
        sizing.arm_supply(path, pin, float("nan"))
    blocks.pop()
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="inventory"):
        sizing.arm_supply(path, hashlib.sha256(path.read_bytes()).hexdigest(), 2.0)
    doc.update(
        status="HOLD",
        tasks=0,
        examples=0,
        attempts=15600,
        refused=5200,
        prep_seconds=13000,
        decisions=dict(held=10400, refused=5200),
    )
    path.write_text(json.dumps(doc))
    held = sizing.arm_supply(path, hashlib.sha256(path.read_bytes()).hexdigest(), 2.0)
    assert held["scenarios"] == []
    assert held["status"] == "HOLD"


def test_cpu_floor_respects_whole_blocks_and_serial_assembly() -> None:
    sizing = importlib.import_module("mixture367.producer_sizing")
    result = sizing.cpu_requirement([1000.0] * 14, 1000, 2.0)
    assert result["ideal_lower_bound"] == 4
    assert result["minimum_workers"] == 4
    assert result["minimum_workers_20pct_spare"] == 5
    assert result["max_parallel_blocks"] == 14
    # More processes cannot overcome a single straggler or a serial bottleneck.
    result = sizing.cpu_requirement([5001.0, 100.0], 0, 2.0)
    assert result["minimum_workers"] is None
    assert result["minimum_workers_20pct_spare"] is None
    assert sizing.cpu_requirement([10.0], 5000, 2.0)["ideal_lower_bound"] is None
    with pytest.raises(ValueError, match="duration"):
        sizing.cpu_requirement([0], 1, 3.0)


def test_packing_trace_must_match_scheduled_id_and_width(tmp_path: Path) -> None:
    audit = importlib.import_module("mixture367.verify_supply")
    events = tmp_path / "events.jsonl"
    ids = [f"{i:064x}" for i in range(4)]
    widths = [8, 16, 32, 512]
    rows: list[dict[str, object]] = [
        dict(
            event="delivered",
            exposure=i,
            key=key,
            episode_id=key,
            task_id=key,
            features=widths[i],
            rows=4096,
            context=3072,
            targets=1024,
        )
        for i, key in enumerate(ids)
    ]
    rows.append(
        dict(
            event="batch_consumed",
            datasets=4,
            targets=4096,
            wait_seconds=0.25,
            started=0,
            finished=1,
        )
    )
    rows.extend(
        dict(event="consumed", exposure=i, key=key, task_id=key, targets=1024)
        for i, key in enumerate(ids)
    )

    def write() -> None:
        events.write_text("".join(json.dumps(r) + "\n" for r in rows))

    write()
    summary = audit.trace(events, ids, widths)
    assert summary["audit_tables_s"] == 4
    assert summary["audit_wait_fraction"] == 0.25
    with pytest.raises(ValueError, match="order"):
        audit.trace(events, list(reversed(ids)), widths)
    with pytest.raises(ValueError, match="shape"):
        audit.trace(events, ids, [8, 16, 32, 256])
    last = rows.pop()
    write()
    with pytest.raises(ValueError, match="incomplete"):
        audit.trace(events, ids, widths)
    rows.append(last)
    rows.insert(0, rows.pop(4))
    write()
    with pytest.raises(ValueError, match="batch"):
        audit.trace(events, ids, widths)


def test_report_distinguishes_accepted_and_packed_family_counts() -> None:
    audit = importlib.import_module("mixture367.verify_supply")
    rows = [
        dict(family="first", accepted=True, decision="scheduled", active=512),
        dict(family="second", accepted=True, decision="surplus", active=16),
        dict(family="third", accepted=False, decision="refused", active=None),
    ]
    summary = audit.mixture(rows)
    assert summary["accepted_families"] == {"first": 1, "second": 1}
    assert summary["families"] == {"first": 1}
    assert summary["refused_families"] == {"third": 1}
    assert summary["feature_cells"] == 512 * 4096
    rows[1]["accepted"] = False
    with pytest.raises(ValueError, match="decision"):
        audit.mixture(rows)


def test_observed_labels_use_context_only_and_check_payload(tmp_path: Path) -> None:
    import numpy as np

    audit = importlib.import_module("mixture367.verify_supply")
    key = "a" * 64
    meta = dict(
        episode_id=key,
        context_targets=["a", "b"] * 1536,
        query_targets=["c"] * 1024,
        classes=list("abcdefghij"),
    )
    path = tmp_path / f"{key}.npz"
    np.savez(path, metadata=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8))
    row = dict(identity=key, classes=10, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    assert audit.context_labels(tmp_path, row) == 2
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        audit.context_labels(tmp_path, row)


def test_shape_support_preserves_scarce_slots_and_excludes_reused_donors() -> None:
    audit = importlib.import_module("mixture367.shape_support")

    def row(key: int, width: int, family: str = "reference") -> dict[str, object]:
        return dict(
            identity=f"{key:064x}",
            source_sha256=f"{key + 100:064x}",
            sha256=f"{key + 200:064x}",
            active=width,
            task_type="multiclass",
            classes=10,
            observed=2,
            shape="ordinary",
            family=family,
        )

    base = [row(1, 8), row(2, 16), row(3, 16), row(4, 32)]
    donors = [row(5, 8, "a"), row(6, 8, "b"), row(7, 16, "a"), row(8, 32, "b")]
    donors[2]["source_sha256"] = base[0]["source_sha256"]
    donors[3]["classes"] = 4
    donors[0]["observed"] = 3
    donors[1]["observed"] = 3
    stats = audit.compare(base, donors)
    assert stats["shared_sources"] == 1
    assert stats["matched_shapes"] == 2
    assert stats["matched_observed"] == 1
    assert stats["eligible_observed"] == 0
    assert stats["eligible_replacements"] == 1
    assert stats["by_family"] == {"a": 1, "b": 1}
    assert stats["query_targets"] == 4096
    assert stats["feature_cells_delta"] == -8 * 4096
    assert stats["excess_by_width"] == {"8": 1, "16": -1}
    with pytest.raises(ValueError, match="duplicate"):
        audit.compare(base, donors[:3] + [donors[0]])
