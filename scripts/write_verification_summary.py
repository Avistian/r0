"""Re-run the Beta network scalar law contracts and write their compact committed summary.

Usage: python3 scripts/run_check.py python scripts/write_verification_summary.py

The checker is `tests/priors/beta_law_contracts.py`, the same code the contract tests
run. Writes docs/verification/laws/network-beta-prior-v1.summary.json and exits
nonzero if any contract fails. Not run by `make check` or pytest; commit its output.
"""

import argparse
import importlib.util
import json
import shlex
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "tests/priors/beta_law_contracts.py"
OUT = ROOT / "docs/verification/laws/network-beta-prior-v1.summary.json"
SCHEMA_VERSION = 1
MAX_BYTES = 20 * 1024


def checker() -> ModuleType:
    spec = importlib.util.spec_from_file_location("beta_law_contracts", CHECKER)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def render(summary: dict[str, Any]) -> str:
    return json.dumps(summary, indent=1, sort_keys=True, allow_nan=False) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--allow-contract-set-change",
        action="store_true",
        help="overwrite a summary that lists different contract ids (say so in the commit)",
    )
    args = parser.parse_args()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    summary = {
        "schema_version": SCHEMA_VERSION,
        "git_head": head,
        "command": shlex.join(["python", *sys.argv]),
        **checker().summarize(),
    }
    if args.out.exists() and not args.allow_contract_set_change:
        before = set(json.loads(args.out.read_text())["contracts"])
        if before != set(summary["contracts"]):
            print(f"FAIL: contract set was {sorted(before)}; see --allow-contract-set-change")
            return 2
    text = render(summary)
    if len(text.encode()) > MAX_BYTES:
        print(f"FAIL: summary is {len(text.encode())} bytes, over {MAX_BYTES}")
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    for cid, result in summary["contracts"].items():
        failed = [name for name, check in result["checks"].items() if not check["passed"]]
        print(f"{result['status']} {cid}" + (f" failed: {', '.join(failed)}" if failed else ""))
    print(f"{summary['status']}: wrote {args.out} ({len(text.encode())} bytes)")
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
