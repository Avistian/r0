"""Build the pinned, user-started sustained CPU-to-GPU supply notebook."""

import argparse
import json
from pathlib import Path

from build_delivery_notebook import build


def build_supply(revision: str, output: Path) -> None:
    build(revision, output)
    notebook = json.loads(output.read_text())
    for cell in notebook["cells"]:
        source = "".join(cell["source"])
        source = source.replace("delivery_benchmark.py", "supply_benchmark.py")
        source = source.replace('/content/r0-delivery"', '/content/r0-supply"')
        cell["source"] = source.splitlines(keepends=True)
    notebook["cells"][0]["source"] = [
        "# Can CPU generation keep the GPU trainer fed?\n\n",
        "Run this notebook yourself on the target GPU. "
        "It uses up to 60 minutes of your allocation; "
        "installation is separate. Limits: 8 GiB host RAM, "
        "75% GPU allocator and 5 GiB storage.\n\n",
        "Resident calibration first tries dataset batches 1/8/32/128/256 within memory limits. "
        "Compatible datasets use tensor batching; the fastest measured batch is frozen. "
        "Each condition warms up for at least 10 seconds, then measures at least 60 seconds, "
        "32 updates and 256 datasets. Three repeats compare a resident-data reference, "
        "a serial control, and "
        "fresh streaming with 1/2/4 CPU workers and queues of 4/16 batches "
        "(where CPUs and memory are available).\n\n",
        "This measures the current trainer and eight-stratum workload. It does not establish "
        "maximum GPU occupancy or 100M-task readiness. "
        "Do not rerun training to obtain a better result.\n",
    ]
    for cell in notebook["cells"]:
        if cell["cell_type"] == "markdown" and "## Run once" in "".join(cell["source"]):
            cell["source"] = [
                "## Run the sustained experiment once\n\n",
                "All settings remain visible; no short pilot selects the serial control. "
                "`KEEPS_UP` requires at least 95% of the resident reference throughput, "
                "at most 5% data wait, production covering at least 95% of consumption, "
                "and measured generation/training overlap in every repeat. "
                "Overlapping uncertainty or incomplete runs remain inconclusive.\n",
            ]
    notebook["cells"].insert(
        4,
        {
            "cell_type": "code",
            "id": "supply-audit",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": """audit = subprocess.run(
    [sys.executable, "scripts/audit_supply_packet.py", str(OUT)],
    cwd=REPO,
    env=ENV,
    capture_output=True,
    text=True,
)
print("Audit exit:", audit.returncode)
print(audit.stdout or "(no stdout)")
if audit.stderr:
    print(audit.stderr)
audit.check_returncode()
""".splitlines(keepends=True),
        },
    )
    for cell in notebook["cells"]:
        if cell["cell_type"] == "markdown" and "## Keep the evidence" in "".join(cell["source"]):
            cell["source"] = [
                "## Keep the evidence\n\n",
                "Copy the full packet to Drive before disconnecting. Copy/readback uses the "
                "remaining original allowance. "
                "Runtime-loss recovery is not part of this capacity check.\n",
            ]
    notebook["cells"].append(
        {
            "cell_type": "code",
            "id": "supply-download",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": """from google.colab import files

files.download(str(OUT / "report.json"))
""".splitlines(keepends=True),
        }
    )
    output.write_text(json.dumps(notebook, indent=1) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", type=Path, default=Path("notebooks/supply_colab.ipynb"))
    args = parser.parse_args()
    build_supply(args.revision, args.out)
