"""Build the thin shared-CLI notebook; pass an immutable implementation revision."""

import argparse
import json
from pathlib import Path


def build(revision: str, output: Path, *, experiment: str = "controlled") -> None:
    cells: list[dict[str, object]] = []

    def markdown(text: str) -> None:
        cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)})

    def code(text: str) -> None:
        text = text.replace('EXPERIMENT = "controlled"', f"EXPERIMENT = {json.dumps(experiment)}")
        cells.append(
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": text.splitlines(True),
            }
        )

    markdown("""# r0: bounded training and checkpoint recovery

Run this notebook yourself. GPU use can consume Colab credits. The default experiment
is shown in the configuration cell; inspect the full configuration before starting.
The dedicated v2 notebook selects the approved cooldown packet by default.
The notebook calls the shared `r0 train` command—there is no notebook-only optimizer.

The initial acceptance allowance is **3,000 updates / 30 minutes total**, including
validation and recovery. Failed thresholds remain failures. Hosted controls and Drive
durability require this walkthrough; a local test does not establish them.
""")
    code(f'''import importlib.util
import subprocess
import sys
from pathlib import Path

REVISION = "{revision}"
assert sys.version_info >= (3, 12), "Python 3.12 or newer is required"
IN_COLAB = bool(importlib.util.find_spec("google") and importlib.util.find_spec("google.colab"))
REPO = Path("/content/r0-training-source") if IN_COLAB else Path.cwd()
if IN_COLAB:
    if not REPO.exists():
        subprocess.run(
            ["git", "clone", "https://github.com/Avistian/r0.git", str(REPO)], check=True
        )
    subprocess.run(["git", "-C", str(REPO), "fetch", "origin", REVISION], check=True)
    subprocess.run(["git", "-C", str(REPO), "checkout", "--detach", REVISION], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "numpy==2.5.5", "torch==2.15.0",
                    "scikit-learn==1.9.1", "xgboost-cpu==3.4.1", "wandb==0.31.3"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", str(REPO)], check=True)
else:
    print("Using the local configured checkout; installation skipped.")
''')
    markdown("""## Storage and runtime

Mount Drive before choosing the run directory if you need persistence across runtime
loss. Otherwise download the complete run archive before disconnecting. Preserve
`budget.json` and all attempt records alongside checkpoints.
""")
    code("""import json
import platform
from datetime import UTC, datetime

import torch

USE_DRIVE = False  # @param {type:"boolean"}
if IN_COLAB and USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
ROOT = (Path("/content/drive/MyDrive/r0-training") if IN_COLAB and USE_DRIVE
        else Path("/content/r0-training" if IN_COLAB else "/tmp/r0-training-notebook"))
OUT = ROOT / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
print({"python": platform.python_version(), "torch": torch.__version__,
       "cuda": torch.cuda.is_available(), "output": str(OUT), "revision": REVISION})
""")
    markdown("""## Choose the experiment explicitly

`controlled` trains the teaching model on the three declared laws. `generated-linear`
and `diverse` use the existing shared generator requests. Their source controls stay
editable below; compatibility checks reject oversized tasks instead of truncating.
`colab-verification` preserves the original constant-LR protocol.
`colab-verification-v2` is the approved cooldown experiment: the learning rate stays
at 0.001 for the first half of each stage, then decreases linearly to 0.0001.
It records learning curves at steps 0, 100, ..., 800 and applies the same final
acceptance thresholds. Both use a fresh directory and the frozen 3,000-update /
30-minute / 8-GiB limits. Do not rerun a failed packet to search for a pass.
`cpu-smoke-v2` checks cooldown/recovery mechanics locally; it does not establish
learning acceptance.
""")
    code("""import tomllib

EXPERIMENT = "controlled"  # @param {type:"string"}
DEVICE = "cuda" if IN_COLAB else "cpu"
COLAB_HOST_MEMORY_GIB = 8  # @param {type:"number"}
TRACKING = "offline"  # @param ["disabled", "offline", "online"]
PROJECT = "r0"  # @param {type:"string"}
ENTITY = ""  # @param {type:"string"}
files = {"controlled": "configs/training/controlled.toml",
         "generated-linear": "configs/training/generated-linear.json",
         "diverse": "configs/training/diverse.json",
         "cpu-smoke": "configs/ci/smoke.toml",
         "colab-verification": "configs/training/colab-verification.toml",
         "cpu-smoke-v2": "configs/training/cpu-smoke-v2.toml",
         "colab-verification-v2": "configs/training/colab-verification-v2.toml"}
source = REPO / files[EXPERIMENT]
document = (json.loads(source.read_text()) if source.suffix == ".json"
            else tomllib.loads(source.read_text()))
document["training"].update(tracking=TRACKING, project=PROJECT)
if ENTITY:
    document["training"]["entity"] = ENTITY
if document["mode"] == "train":
    document["training"]["device"] = DEVICE
    if IN_COLAB:
        document["training"]["max_memory_gib"] = COLAB_HOST_MEMORY_GIB
# Edit ordinary experiment controls here. Never mutate the frozen acceptance settings.
# For generated tasks: document["sources"][0]["recipe"] exposes the task/feature/shape controls.
# Edit categorical mixture weights/requests through construction.controls_json.
print(json.dumps(document, indent=2))
""")
    markdown("""## Start the selected run

Review the complete configuration above. New ordinary Colab runs expose an 8-GiB
host-memory limit; the controlled example retains its 256-update/five-minute limit.
GPU memory is measured separately. A failed run keeps its original budget and status;
changed limits require a new run directory. Frozen verification settings are not edited
by the ordinary-run memory control. For online W&B, authenticate yourself using
W&B's interactive login first; never put a key in this notebook. This cell starts only
the selected bounded run. A FAIL or INCOMPLETE result is retained for diagnosis.
""")
    code("""from r0.modules.cli import train_document

if document["training"].get("device") == "cuda" and not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA GPU unavailable. Select a GPU runtime in Colab and rerun setup, then check "
        "torch.cuda.is_available(). For an ordinary CPU experiment, explicitly set "
        "DEVICE to 'cpu' and rerun the configuration cell. No training was started."
    )
OUT.mkdir(parents=True, exist_ok=False)
CONFIG = OUT / "training-config.json"
CONFIG.write_text(json.dumps(document, indent=2))
REPORT = train_document(CONFIG, OUT)
print(json.dumps(REPORT, indent=2))
""")
    markdown("""## Inspect the evidence

Check overfitting, held-out losses and oracle distances separately. Inspect the paired
recovery differences and negative controls. Initial architecture sensitivity to labels
is not itself learned context use. Known exact-posterior limitations remain visible.
""")
    code("""try:
    from IPython.display import HTML, display
    display(HTML((OUT / "report.html").read_text()))
except ImportError:
    print("Open", OUT / "report.html", "in a browser; browser rendering NOT_RUN here")
print("Attempt traces:", list(OUT.rglob("trace.jsonl")))
print("Recovery checkpoints:", list(OUT.rglob("complete.json")))
print("Learning curves:", list(OUT.glob("learning-*/curve/step-*.json")))
""")
    markdown("""## Resume an interrupted ordinary run

Use its original configuration, run directory and budget. Providing the run directory
selects the latest valid checkpoint and records any fallback. A device change must be
explicit and loses the same-device numerical-equivalence claim. The acceptance packet
has its own controlled restart demonstration; this cell does not restart its whole protocol.
""")
    code("""RESUME_RUN = ""  # @param {type:"string"}
if RESUME_RUN:
    previous = Path(RESUME_RUN)
    resumed = train_document(previous / "training-config.json", previous, previous)
    print(json.dumps(resumed, indent=2))
else:
    print("Set RESUME_RUN to resume an interrupted ordinary run; no resume started.")
""")
    markdown("""## Download and record the hosted walkthrough

`evidence.zip` omits checkpoint binaries; the full archive below preserves working
checkpoints and budget history for recovery. Checkpoints never belong in git. Confirm
Drive restore and downloads yourself; do not mark them verified merely because the files exist.
""")
    code("""import shutil
ARCHIVE = Path(shutil.make_archive(str(OUT) + "-full", "zip", OUT))
print({"evidence": str(OUT / "evidence.zip"), "full_run": str(ARCHIVE)})
if IN_COLAB:
    from google.colab import files
    files.download(str(ARCHIVE))
""")
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    output.write_text(json.dumps(notebook, indent=1) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", type=Path, default=Path("notebooks/training.ipynb"))
    parser.add_argument("--experiment", default="controlled")
    args = parser.parse_args()
    build(args.revision, args.out, experiment=args.experiment)
