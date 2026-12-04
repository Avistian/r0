"""Packaged generator examples: unchanged requests, not a second sampling policy."""

import json
from pathlib import Path
from typing import Any


def request_presets() -> dict[str, Any]:
    root = Path(__file__).parent / "web/request_presets"
    return {
        path.stem: {
            "group": "Spatial tasks" if path.stem.startswith("spatial-") else "Trees and forests",
            "label": path.stem.removesuffix("-cpu").replace("-", " "),
            "source": f"configs/generation/{path.name}",
            "request": json.loads(path.read_text()),
            "request_json": path.read_text(),
        }
        for path in sorted(root.glob("*.json"))
    }
