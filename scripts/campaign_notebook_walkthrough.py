"""Run campaign notebook data cells locally without installation or Drive access."""

import argparse
import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import r0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if not Path(r0.__file__).resolve().is_relative_to(root / "src"):
        raise ValueError("Walkthrough must import this checkout")
    notebook_path = root / "notebooks/generation-campaign.ipynb"
    notebook = json.loads(notebook_path.read_text())
    cells = ["".join(cell["source"]) for cell in notebook["cells"]]
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            compile(cells[index], f"<cell-{index}>", "exec")
    revision = next(
        ast.literal_eval(statement.value)
        for statement in ast.parse(cells[2]).body
        if isinstance(statement, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "REVISION" for target in statement.targets
        )
    )
    subprocess.run(["git", "diff", "--exit-code", revision, "--", "src"], cwd=root, check=True)
    args.out.mkdir(parents=True, exist_ok=False)
    evidence = args.out.resolve()
    output = evidence / "campaign"
    output.mkdir()

    def execute(index: int, *, selection: str | None = None, name: str = "") -> None:
        code = cells[index]
        if selection is not None:
            original = 'PILOT = "broad-with-frequencies"'
            if code.count(original) != 1:
                raise ValueError("Notebook selection contract changed")
            code = code.replace(original, f"PILOT = {selection!r}")
        # Execute the actual helper and data cells in a fresh interpreter, as a
        # reconnect would. Only environment paths and the selected pilot change.
        prelude = (
            "import os, subprocess\nfrom pathlib import Path\n"
            f"REPO = Path({str(root)!r})\n"
            f"PYTHON = Path({sys.executable!r})\nOUTPUT = Path({str(output)!r})\n"
        )
        source = prelude + cells[5] + "\n" + code
        result = subprocess.run(
            [sys.executable, "-c", source], cwd=root, text=True, capture_output=True, check=False
        )
        (evidence / f"{name or index}.log").write_text(result.stdout + result.stderr)
        if result.returncode:
            raise RuntimeError(f"Cell {index} failed; inspect {evidence / f'{name or index}.log'}")

    execute(7, selection="four-stratum-demo", name="plan")
    original_plan = (output / "requested-plan.json").read_bytes()
    execute(7, selection="saved-plan", name="reload-plan")
    assert (output / "requested-plan.json").read_bytes() == original_plan
    execute(9, name="generate")

    def archives() -> dict[str, str]:
        return {
            str(path.relative_to(output)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted((output / "shards").rglob("data-*.zip"))
        }

    before = archives()
    assert len(before) == 4, "expected four committed two-task archives"
    execute(9, name="resume")
    assert archives() == before, "resume changed committed archives"
    summaries = [
        json.loads(line)
        for line in (evidence / "resume.log").read_text().splitlines()
        if line.startswith('{"shard":')
    ]
    assert len(summaries) == 4
    assert all(item["summary"]["generated"] == 0 for item in summaries)
    assert all(item["summary"]["completed"] == 2 for item in summaries)
    execute(11, name="verify-reload")
    execute(16, name="100m-plan-only")
    execute(14, name="seal")
    assert archives() == before
    report = {
        "scope": "local data cells; hosted setup, Drive and runtime reset NOT_RUN",
        "source_revision": revision,
        "notebook_sha256": hashlib.sha256(notebook_path.read_bytes()).hexdigest(),
        "tasks": 8,
        "resume_generated": 0,
        "archives": before,
        "production": "plan only; no 100M execution",
    }
    (evidence / "walkthrough.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
