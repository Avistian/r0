"""Build a thin Colab notebook pinned to a published implementation commit."""

import argparse
import json
import re
from pathlib import Path


def build(revision: str, output: Path) -> None:
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("supply the full implementation commit SHA")
    cells: list[dict[str, object]] = []

    def markdown(text: str) -> None:
        cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)})

    def code(text: str) -> None:
        cells.append(
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": text.splitlines(True),
            }
        )

    markdown("""# r0: measure synthetic task delivery

This user-started experiment compares CPU streaming, saved task files and caching
while the same learner trains on the same tasks. It does not generate 100M datasets.

The shared harness enforces a 60-minute execution budget, 8 GiB host memory,
75% GPU allocator limit and 5 GiB storage. GPU execution consumes your Colab allocation.
Installation is separate. A failed or incomplete packet remains evidence; do not
silently rerun it to search for a winning result.
""")
    code(f'''import subprocess
import sys
from pathlib import Path

REVISION = "{revision}"
assert sys.version_info >= (3, 12), "Python 3.12+ required"
REPO = Path("/content/r0-delivery-source")
if not REPO.exists():
    subprocess.run(["git", "clone", "https://github.com/Avistian/r0.git", str(REPO)], check=True)
subprocess.run(["git", "-C", str(REPO), "fetch", "origin", REVISION], check=True)
subprocess.run(["git", "-C", str(REPO), "checkout", "--detach", REVISION], check=True)
subprocess.run(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "numpy==2.5.5",
        "torch==2.15.0",
        "scikit-learn==1.9.1",
        "xgboost-cpu==3.4.1",
        "wandb==0.31.3",
    ],
    check=True,
)
subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", str(REPO)], check=True)''')
    markdown("""## Run once on the current GPU allocation

All task files and caches use Colab local disk. The runner records the actual GPU,
freezes its manifest after the pilot, rotates condition order, and retains failures.
Three repeats are requested; unsupported or unfinished conditions stay explicit.
""")
    code("""import os
from datetime import UTC, datetime

import torch

assert torch.cuda.is_available(), "Select a GPU runtime; there is no silent CPU fallback"
OUT = Path("/content/r0-delivery") / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
ENV = {
    **os.environ,
    "PYTHONPATH": str(REPO / "src"),
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}
completed = subprocess.run(
    [
        sys.executable,
        "scripts/delivery_benchmark.py",
        "--out",
        str(OUT),
        "--device",
        "cuda",
        "--seconds",
        "3600",
        "--repetitions",
        "3",
    ],
    cwd=REPO,
    env=ENV,
)
print("Exit:", completed.returncode, "Evidence:", OUT)
if (OUT / "report.md").exists():
    print((OUT / "report.md").read_text())""")
    markdown("""## Keep the evidence

Mount Drive and copy the complete packet before disconnecting. Use the transfer
helper so its time, byte count and hash checks are retained. The transfer uses only
remaining execution time; a budget-exhausted packet needs a separately authorized
transfer allowance. A failed copy is not durable recovery evidence.

For review inspect `report.json`, `manifest.json`, `attempts.json`, each raw
`events.jsonl`, and the recovery folder. Local recovery checks simulate interruption;
a real hosted runtime loss and Drive restoration remain separate evidence.
""")
    code("""from google.colab import drive

drive.mount("/content/drive")
DESTINATION = Path("/content/drive/MyDrive/r0-delivery") / OUT.name
subprocess.run(
    [
        sys.executable,
        "scripts/delivery_transfer.py",
        "--source",
        str(OUT),
        "--destination",
        str(DESTINATION),
    ],
    cwd=REPO,
    env=ENV,
    check=True,
)""")
    identifiers = ("intro", "install", "run-intro", "run", "transfer-intro", "transfer")
    for cell, identifier in zip(cells, identifiers, strict=True):
        cell["id"] = identifier
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "cells": cells,
                "metadata": {
                    "kernelspec": {
                        "display_name": "Python 3",
                        "language": "python",
                        "name": "python3",
                    }
                },
                "nbformat": 4,
                "nbformat_minor": 5,
            },
            indent=1,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", type=Path, default=Path("notebooks/task_delivery_colab.ipynb"))
    args = parser.parse_args()
    build(args.revision, args.out)
