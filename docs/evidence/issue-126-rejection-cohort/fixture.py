"""Prepare genuine saved task returns before browser inspection."""

import hashlib
import json
import runpy
from dataclasses import asdict
from pathlib import Path

root = Path("/tmp/r0-rejection-cohort-browser")
if (root / "cohort").exists():
    raise SystemExit("Fixture exists; preserve it or choose another output directory.")
helpers = runpy.run_path("tests/explorer/test_rejection_cohort.py")
request, entries = helpers["cohort_fixture"](root, True)
Path("/tmp/r0-rejection-cohort-fixture.json").write_text(
    json.dumps(
        {
            "request": json.dumps(asdict(request)),
            "entries": entries,
        }
    )
)
Path("/tmp/r0-rejection-cohort-before.json").write_text(
    json.dumps(
        {
            str(path.relative_to(root)): {
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "mtime_ns": path.stat().st_mtime_ns,
            }
            for path in root.rglob("*")
            if path.is_file()
        }
    )
)
