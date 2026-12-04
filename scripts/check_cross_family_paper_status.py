"""Validate requirement preservation/accounting; do not infer semantic acceptance."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "docs/research/issue-30-paper-status"


def main() -> None:
    original = {
        row["id"]: row
        for path in sorted((ROOT / "docs/research").glob("0028-source-options-*.json"))
        for row in json.loads(path.read_text())
        if row["disposition"] in ("INTERFACE_30", "INTERFACE_29_30", "INTERFACE_30_39")
    }
    rows = [r for p in sorted(DIRECTORY.glob("records-*.json")) for r in json.loads(p.read_text())]
    seen: set[str] = set()
    allowed = {"implemented_verified", "implemented_unverified", "missing", "source_undisclosed"}
    for row in rows:
        key = row["original"]["id"]
        if key in seen or row["original"] != original[key]:
            raise ValueError("original requirements must remain exact and unique")
        seen.add(key)
        if row["status"] not in allowed or not row["verified_scope"] or not row["remaining"]:
            raise ValueError("each requirement needs a scoped status and explicit remaining work")
        for path in row["documentation"] + row["evidence"]:
            if not path.startswith("https://") and not (ROOT / path).exists():
                raise ValueError(f"missing local reference: {path}")
    if seen != set(original):
        raise ValueError("cross-family source inventory coverage differs")
    print(f"{len(rows)} exact source requirements accounted for; semantic claims require review")


if __name__ == "__main__":
    main()
