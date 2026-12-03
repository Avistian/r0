"""Packaged generator examples: unchanged requests, not a second sampling policy."""

import json
from pathlib import Path
from typing import Any

_PRESENTATION = {
    "soft-oblique-tree-cpu": (
        "soft oblique tree — compiled network snapshot",
        "Retained compiled network only: source tree splits and probability-mass paths "
        "were not archived. Inspect its network architecture and exact response curve. "
        "For source tree inspection, choose receipt backed soft tree.",
    ),
    "sampled-tree-extension-cpu": (
        "sampled tree extension — compiled network snapshot",
        "This historical sampled result retains compiled network weights, not the "
        "sampling receipt/source topology. Network inspection and exact curves remain "
        "available. Choose receipt backed soft tree for retained source tree paths.",
    ),
    "receipt-backed-soft-tree-cpu": (
        "receipt backed soft tree — sampled source topology",
        "Samples only the soft family through the existing tree-extension constructor "
        "and retains its exact receipt. Inspect source gates, leaf models and "
        "probability-mass paths; component responses evaluate the compiled member.",
    ),
    "per-task-tree-extension-cpu": (
        "per task tree extension — sampled hard or soft, retained receipt",
        "Samples hard or soft extensions and retains construction receipts. For a "
        "guaranteed soft source example, choose receipt backed soft tree.",
    ),
}


def request_presets() -> dict[str, Any]:
    root = Path(__file__).parent / "web/request_presets"
    return {
        path.stem: {
            "group": "Spatial tasks" if path.stem.startswith("spatial-") else "Trees and forests",
            "label": _PRESENTATION.get(
                path.stem, (path.stem.removesuffix("-cpu").replace("-", " "), "")
            )[0],
            "inspection_note": _PRESENTATION.get(path.stem, ("", ""))[1],
            "source": f"configs/generation/{path.name}",
            "request": json.loads(path.read_text()),
            "request_json": path.read_text(),
        }
        for path in sorted(root.glob("*.json"))
    }
