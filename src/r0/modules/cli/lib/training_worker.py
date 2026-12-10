"""Isolated CLI training worker; never starts cloud resources."""

import sys
from pathlib import Path

from r0.modules.cli.lib.training_config import GeneratedSource, load_training_document
from r0.modules.training import run_training, verify_training


def main() -> None:
    path, out = Path(sys.argv[1]), Path(sys.argv[2])
    resume = Path(sys.argv[3]) if len(sys.argv) == 4 else None
    document, config = load_training_document(path)
    if document["mode"] == "train":
        source = GeneratedSource(document["sources"], config) if document.get("sources") else None
        result = run_training(config, out, resume=resume, source=source)
    else:
        if resume is not None:
            raise ValueError(
                "resume individual training checkpoints; do not silently rerun verification"
            )
        result = verify_training(
            out,
            profile="cpu" if document["mode"] == "cpu-smoke" else "colab",
            tracking=config.tracking,
            project=config.project,
            entity=config.entity,
        )
    raise SystemExit(0 if result["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
