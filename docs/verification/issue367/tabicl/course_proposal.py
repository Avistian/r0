"""Prepare a synthetic-only classroom decision before revealing the measured runs."""

import argparse
import hashlib
import json
from pathlib import Path

import course_lab
import matched_catalog as catalog

HERE = Path(__file__).parent
KEEP = ("key", "policy", "counts", "tasks", "pools", "coverage", "replacements")


def build(source, seal, target):
    study = catalog.read_export(source, seal)
    # Whitelist aggregate inputs only. The official score and choice stay with the instructor.
    text = "".join(
        json.dumps({k: row[k] for k in KEEP}, sort_keys=True, allow_nan=False) + "\n"
        for row in study["rows"].values()
    )
    raw = text.encode("ascii")
    digest = hashlib.sha256(raw).hexdigest()
    template = HERE / "course" / "proposal.py.in"
    program = template.read_text(encoding="utf-8").replace("__DIGEST__", digest)
    document = course_lab.notebook(program)
    materials = {
        "assignment.md": (HERE / "course" / "assignment.md").read_bytes(),
        "candidates.jsonl": raw,
        "proposal.ipynb": (json.dumps(document, indent=1, ensure_ascii=False) + "\n").encode(),
        "proposal.py": program.encode(),
    }
    target.mkdir()
    for name, data in materials.items():
        with (target / name).open("xb") as file:
            file.write(data)
    return study["sensitivity"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", required=True, help="SHA-256 of the fixed choice record")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(HERE / "recipe-catalog", args.seal, args.out)
