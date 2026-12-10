"""Isolated CLI training worker; never starts cloud resources."""

import os
import signal
import sys
from pathlib import Path
from types import FrameType

from r0.modules.cli.lib.training_config import (
    VERIFICATION_PROFILES,
    GeneratedSource,
    load_training_document,
)
from r0.modules.training import (
    request_stop,
    run_training,
    verify_training,
    write_training_report,
)


def _stop(_number: int, _frame: FrameType | None) -> None:
    request_stop()


def main() -> None:
    signal.signal(signal.SIGUSR1, _stop)
    path, out = Path(sys.argv[1]), Path(sys.argv[2])
    (out / f".worker-ready-{os.getpid()}").touch()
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
            profile=VERIFICATION_PROFILES[document["mode"]],
            tracking=config.tracking,
            project=config.project,
            entity=config.entity,
        )
    raise SystemExit(0 if result["status"] == "PASS" else 1)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as error:
        write_training_report(
            Path(sys.argv[2]), {"status": "FAIL", "reason": f"{type(error).__name__}: {error}"}
        )
        raise
