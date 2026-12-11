"""Private process entrypoint for an optional, unmodified official prior."""

import contextlib
import hashlib
import importlib
import importlib.metadata
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PIN = "5cbfd7911897f727e858bafab0ebc4eca513a97c"


def block_network(event: str, _args: object) -> None:
    if event in ("socket.connect", "socket.getaddrinfo", "socket.bind"):
        raise RuntimeError("network disabled in official source worker")


def check_source(checkout: Path) -> None:
    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", "-c", "core.fsmonitor=false", "-C", str(checkout), *args],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()

    if git("rev-parse", "HEAD") != PIN or git("status", "--porcelain"):
        raise ValueError("official source requires the clean pinned checkout")


def send(value: dict[str, Any]) -> None:
    print(json.dumps(value, allow_nan=False, separators=(",", ":")), flush=True)


def main() -> None:
    config = json.loads(sys.argv[1])
    folder = Path(sys.argv[2])
    checkout = Path(config["checkout"])
    sys.addaudithook(block_network)
    sys.path[:0] = [str(checkout / "src"), *config["dependency_paths"]]
    check_source(checkout)
    with contextlib.redirect_stdout(sys.stderr):
        import numpy as np
        import torch

        prior_module: Any = importlib.import_module("tabicl.prior")
        config_module: Any = importlib.import_module("tabicl.prior.graph_lib._config")
        for module in (sys.modules["tabicl"], prior_module, config_module):
            module_file = module.__file__
            if not isinstance(module_file, str) or not Path(module_file).resolve().is_relative_to(
                (checkout / "src/tabicl").resolve()
            ):
                raise ValueError("imported native module is outside the pinned checkout")
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        native_config = config_module.PriorConfig(
            filter_unpredictable_graphs=True, filter_unpredictable_datasets=True
        )
        settings = {
            "regression": config["task"] == "regression",
            "prior_type": "graph_scm",
            "batch_size": 1,
            "batch_size_per_gp": 1,
            "min_features": config["features"],
            "max_features": config["features"],
            "max_classes": config["max_classes"],
            "max_seq_len": config["rows"],
            "min_train_size": config["context_rows"],
            "max_train_size": config["context_rows"] + 1,
            "n_jobs": 1,
            "num_threads_per_generate": 1,
            "device": "cpu",
        }
        prior = prior_module.PriorDataset(config=native_config, **settings)
    versions = {}
    for package in (
        "torch",
        "numpy",
        "scipy",
        "scikit-learn",
        "einops",
        "psutil",
        "joblib",
        "threadpoolctl",
    ):
        versions[package] = importlib.metadata.version(package)
    for package in ("xgboost", "xgboost-cpu"):
        with contextlib.suppress(importlib.metadata.PackageNotFoundError):
            versions[package] = importlib.metadata.version(package)
    environment = {
        "python": sys.version,
        "versions": versions,
        "module_files": {
            name: str(sys.modules[name].__file__)
            for name in ("tabicl", "torch", "numpy", "scipy", "sklearn", "einops", "psutil")
        },
        "threads": 1,
        "network": "Python socket audit blocked; offline flags enabled",
    }
    check_source(checkout)
    send(
        {
            "status": "ready",
            "source_commit": PIN,
            "environment": environment,
            "native_settings": {"prior": settings, "config": vars(native_config)},
        }
    )
    for line in sys.stdin:
        request = json.loads(line)
        task_id = request["task_id"]
        identity = f"official-tabiclv2-v1:{config['seed']}:{task_id}"
        numpy_digest = hashlib.sha256(f"{identity}:numpy".encode()).digest()
        seeds: dict[str, Any] = {
            "sha256": hashlib.sha256(identity.encode()).hexdigest(),
            "python": int.from_bytes(
                hashlib.sha256(f"{identity}:python".encode()).digest(), "little"
            ),
            "numpy": [int.from_bytes(numpy_digest[i : i + 4], "little") for i in range(0, 32, 4)],
            "torch": int.from_bytes(
                hashlib.sha256(f"{identity}:torch".encode()).digest()[:8], "little"
            ),
        }
        check_source(checkout)
        random.seed(seeds["python"])
        np.random.seed(seeds["numpy"])  # noqa: NPY002 -- pinned upstream consumes this global stream
        torch.manual_seed(seeds["torch"])  # pyright: ignore[reportUnknownMemberType]
        started = time.monotonic()
        with contextlib.redirect_stdout(sys.stderr):
            x, y, active, lengths, train_sizes = prior.get_batch()
        seconds = time.monotonic() - started
        if lengths.tolist() != [config["rows"]] or train_sizes.tolist() != [config["context_rows"]]:
            raise ValueError("native row partition differs from requested task")
        check_source(checkout)
        np.savez(folder / "output.npz", x=x[0].cpu().numpy(), y=y[0].cpu().numpy())
        send(
            {
                "status": "ok",
                "source_commit": PIN,
                "task_id": task_id,
                "active_features": int(active[0]),
                "context_rows": int(train_sizes[0]),
                "generation_seconds": seconds,
                "seed_receipt": seeds,
            }
        )


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        send({"status": "error", "error": f"{type(error).__name__}: {error}"[:2000]})
        raise SystemExit(1) from error
