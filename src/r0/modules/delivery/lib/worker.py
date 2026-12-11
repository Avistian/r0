"""Local subprocess entry; this never provisions cloud resources."""

import json
import sys
from pathlib import Path

import torch

from r0.modules.delivery.lib.contracts import Manifest
from r0.modules.delivery.lib.recovery import verify_delivery_recovery
from r0.modules.delivery.lib.report import write_json
from r0.modules.delivery.lib.run import run_delivery_case
from r0.modules.delivery.lib.supply_run import run_supply_case
from r0.modules.delivery.lib.transfer import copy_payload
from r0.modules.model import LearnerConfig
from r0.modules.training import TrainingConfig


def main() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    document = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    if document["action"] == "transfer":
        copy_payload(Path(document["source"]), Path(document["destination"]), document["custody"])
        return
    manifest = Manifest.from_document(document["manifest"])
    values = document["training"]
    values["model"] = LearnerConfig(**values["model"])
    config = TrainingConfig(**values)
    if document["action"] == "supply":
        result = run_supply_case(manifest, config, out, **document["supply"])
    elif document["action"] == "recovery":
        result = verify_delivery_recovery(manifest, config, out, **document.get("recovery", {}))
    else:
        result = run_delivery_case(manifest, config, out, **document["delivery"])
    raise SystemExit(0 if result["status"] in ("PASS", "COMPLETED") else 1)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        write_json(
            Path(sys.argv[2]) / "worker-failure.json",
            {"error": str(error), "error_type": type(error).__name__},
        )
        raise
