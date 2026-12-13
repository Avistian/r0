"""Offline gate behavior. No benchmark inputs required."""

import hashlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from benchmark_report import CACHED_PACK, SEEDS, deltas, report, summary, validate, verdict
from benchmark_sources import ROOT, catalogs, csv_rows, declarations, features, inputs, status


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Benchmark(unittest.TestCase):
    def test_denominators_include_unmeasurable_ids(self):
        scope = catalogs()
        assert len(scope) == 123
        assert Counter(status(r, {}) for r in scope.values()) == {
            "MISSING": 115,
            "SHORT": 4,
            "EXCLUDED": 4,
        }
        assert all(status(scope[i], {}) == "EXCLUDED" for i in [23, 44, 1480, 1510])

    def test_protected_alias_never_requires_an_array(self):
        row = catalogs()[1590]
        for alias in ("OpenML__cmc__23", "Spam-base", "WDBC", "Dry Bean Dataset"):
            assert status(row, {1590: {"origin": alias}}) == "EXCLUDED"

    def test_changed_array_and_unexpected_columns_fail(self):
        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / "1590.npy"
            np.save(file, np.zeros((614, 3)))
            item = dict(sha256=digest(file), nominal="")
            row = dict(dataset=1590, rows=614, predictors=2)
            with pytest.raises(ValueError, match="shape"):
                features(Path(root), row, item)
            np.save(file, np.zeros((614, 2)))
            with pytest.raises(ValueError, match="digest"):
                features(Path(root), row, item)

    def test_zero_is_not_a_gain_and_partial_coverage_cannot_pass(self):
        assert verdict(72, 10, 0.9) == "HOLD"
        assert verdict(72, 72, 0) == "HOLD"
        assert verdict(72, 72, -0.01) == "HOLD"
        assert verdict(72, 72, 0.01) == "PASS"

    def test_paired_references_stay_in_one_block(self):
        # Opposite outcomes in each block cancel for every bootstrap draw.
        wins = np.tile([[1, -1]], (16, 1))
        assert deltas(wins) == (0.0, 0.0, 0.0, 0)

    def test_partial_sources_are_reported_without_probing_other_files(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            manifest = folder / "manifest.csv"
            header = (ROOT / "manifest.csv").read_text().splitlines()[0]
            manifest.write_text(
                header + "\n23,other,1,,,,public-features-only\n"
                "3,CMC,1,,,,public-features-only\n"
                "1590,withheld,2,,,,excluded\n"
            )
            inventory, tables = inputs(folder, digest(manifest))
            assert not tables
            assert len(inventory) == 123
            assert sum(r["status"] == "EXCLUDED" for r in inventory) == 6

    def test_manifest_must_be_pinned_and_dataset_and_content_unique(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "manifest.csv"
            header, one, *_ = (ROOT / "manifest.csv").read_text().splitlines()
            for extra in [one, one.replace("1590,", "1461,"), one.replace("1590,", "999999,")]:
                path.write_text("\n".join([header, one, extra]) + "\n")
                with pytest.raises(ValueError, match="digest"):
                    declarations(path, CACHED_PACK)
                with pytest.raises(ValueError, match="declaration|reused"):
                    declarations(path, digest(path))

    def test_recount_requires_all_rows_and_correct_sample_size(self):
        rows = csv_rows(ROOT / "hits.csv")
        inventory = csv_rows(ROOT / "availability.csv")
        for r in inventory:
            r["dataset"] = int(r["dataset"])
        for bad in [
            rows[:-1],
            rows + [rows[0]],
            [dict(rows[0], primary="101"), *rows[1:]],
            [dict(rows[0], matched="99"), *rows[1:]],
        ]:
            with pytest.raises(ValueError, match="incomplete|repeated|invalid hit|support sizes"):
                validate(bad, inventory)

    def test_tab_arena_mixed_task_counts_and_missing_context(self):
        rows = [dict(status="MEASURED", dataset=i) for i in [46913, 46954]]
        counts = {(j, s, i): [50, 51, 50, 49, 52] for j, s in SEEDS for i in [46913, 46954]}
        measured = summary(rows, counts)
        assert measured["profiles"]["primary"]["full"] == "PASS"
        assert measured["profiles"]["nine"]["full"] == "HOLD"
        assert measured["profiles"]["history"]["full"] == "HOLD"
        incomplete = summary([*rows, dict(status="NO_CONTEXT", dataset=46921)], counts)
        assert incomplete["profiles"]["primary"]["eligible"] == "HOLD"

    def test_saved_report_replays(self):
        actual = report(ROOT, CACHED_PACK)
        assert actual == json.loads((ROOT / "summary.json").read_bytes())
        assert actual["groups"]["CC18"]["profiles"]["primary"]["mean"] == 6.304375
        assert actual["groups"]["TabArena"]["profiles"] == {}
        assert all(r["full"] == "HOLD" for r in actual["decision"].values())
