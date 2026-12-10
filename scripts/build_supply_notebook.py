"""Build the pinned, user-started sustained CPU-to-GPU supply notebook."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from build_delivery_notebook import build


def build_supply(revision: str, output: Path) -> None:
    with TemporaryDirectory() as temporary:
        template = Path(temporary) / "template.ipynb"
        build(revision, template)
        notebook = json.loads(template.read_text())
    cells = {cell["id"]: cell for cell in notebook["cells"]}
    required = {"intro", "install", "run-intro", "run", "transfer-intro", "transfer"}
    if set(cells) != required or len(cells) != len(notebook["cells"]):
        raise ValueError("shared notebook cell contract changed")
    for key in ("install", "run", "transfer"):
        if cells[key]["cell_type"] != "code":
            raise ValueError(f"shared {key} cell is no longer code")
    cells["intro"]["source"] = [
        "# Can CPU generation keep the GPU trainer fed?\n\n",
        "Run this yourself on the target GPU. It uses up to 60 minutes of your allocation; "
        "installation is separate. Limits: 8 GiB host RAM, "
        "75% GPU allocator and 5 GiB storage.\n\n",
        "Resident calibration tries dataset batches 1/8/32/128/256 within memory limits. "
        "Compatible datasets use tensor batching; the fastest measured batch is frozen. "
        "Calibration warms up for 10 seconds. Sustained conditions warm up for 10 seconds, "
        "then measure at least 60 seconds, 8 updates and 256 datasets. Three repeats compare "
        "a resident-data reference, serial control, and fresh streaming with 1/2/4 CPU workers "
        "using threads versus spawned processes at queue depth four, where CPUs and memory "
        "allow. Per-generator and pipeline costs are reported. A separate instrumented "
        "resident sample records Python preprocessing and tensor-copy traces; its timing "
        "is excluded from throughput verdicts.\n\n",
        "This measures the current trainer/workload, not maximum GPU occupancy or 100M-task "
        "readiness. Do not rerun training to obtain a better result.\n",
    ]
    cells["run-intro"]["source"] = [
        "## Run the sustained experiment once\n\n",
        "All supply settings remain visible. `KEEPS_UP` requires at least 95% of resident "
        "throughput, at most 5% data wait, production covering at least 95% of consumption, "
        "and generation/training overlap in every sustained repeat. Incomplete or noisy "
        "measurements cannot qualify. Progress is printed for each attempt.\n",
    ]
    cells["run"]["source"] = """import os
from datetime import UTC, datetime

import torch

assert torch.cuda.is_available(), "Select a GPU runtime"
OUT = Path("/content/r0-supply") / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
ENV = {
    **os.environ,
    "PYTHONPATH": str(REPO / "src"),
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}
process = subprocess.Popen(
    [
        sys.executable,
        "scripts/supply_benchmark.py",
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
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
)
assert process.stdout is not None
for line in process.stdout:
    print(line, end="", flush=True)
print("Exit:", process.wait(), "Evidence:", OUT)
""".splitlines(keepends=True)
    cells["audit"] = {
        "cell_type": "code",
        "id": "audit",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": """import json

audit = subprocess.run(
    [sys.executable, "scripts/audit_supply_packet.py", str(OUT)],
    cwd=REPO,
    env=ENV,
    capture_output=True,
    text=True,
)
(OUT / "audit-result.json").write_text(
    json.dumps({"exit": audit.returncode, "stdout": audit.stdout, "stderr": audit.stderr}, indent=2)
)
print("Audit exit:", audit.returncode)
print(audit.stdout or "(no stdout)")
if audit.stderr:
    print(audit.stderr)
audit.check_returncode()
""".splitlines(keepends=True),
    }
    cells["transfer-intro"]["source"] = [
        "## Keep the evidence\n\n",
        "Copy the full packet to Drive before disconnecting. Copy/readback uses the "
        "remaining original allowance. Runtime-loss recovery is a separate check.\n",
    ]
    cells["download"] = {
        "cell_type": "code",
        "id": "download",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": """from google.colab import files

files.download(str(OUT / "report.json"))
""".splitlines(keepends=True),
    }
    order = (
        "intro",
        "install",
        "run-intro",
        "run",
        "audit",
        "transfer-intro",
        "transfer",
        "download",
    )
    notebook["cells"] = [cells[key] for key in order]
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            cell["source"] = "".join(cell["source"]).rstrip().splitlines(keepends=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(notebook, indent=1) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", type=Path, default=Path("notebooks/supply_colab.ipynb"))
    args = parser.parse_args()
    build_supply(args.revision, args.out)
