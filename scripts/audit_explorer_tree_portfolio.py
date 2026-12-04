"""Run actual preset and coverage-scheduler tree diagnostics; retain separate outcomes."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from r0.modules import priors as p
from r0.modules.explorer import ExplorerSession
from r0.modules.explorer.lib.coverage_preview import preview_coverage_request


def audit(output: Path, only: list[str] | None = None) -> None:
    output.mkdir(parents=True, exist_ok=True)
    session = ExplorerSession(output / "archives")
    presets = session.request("request_presets", {})["presets"]
    caps = asdict(p.CausalLimits(nodes=4096, working_bytes=1024**3))
    summaries: list[dict[str, Any]] = []
    for name, preset in presets.items():
        if only is not None and name not in only:
            continue
        if not any(token in name for token in ("tree", "forest")):
            continue
        document = preset["request"]
        positions: list[tuple[int, str | None]] = [(0, None)]
        if "strata" in document:
            representatives: dict[str, int] = {}
            for position in range(document["total"]):
                _, receipt = preview_coverage_request(document, position=position, seed=0)
                representatives.setdefault(receipt["stratum"], position)
            if set(representatives) != {s["key"] for s in document["strata"]}:
                raise ValueError("a coverage stratum has no scheduler position")
            positions = [(position, key) for key, position in representatives.items()]
        for position, stratum in positions:
            started = time.monotonic()
            case: dict[str, Any] = {
                "name": name,
                "position_or_task_id": position,
                "stratum": stratum,
                "seed_override": 0,
                "inspection_caps": caps,
            }
            stages: dict[str, Any] = {}
            case["stages"] = stages

            def run(
                stage: str, action: str, data: dict[str, Any], stages: dict[str, Any] = stages
            ) -> Any:
                try:
                    result = session.request(action, data)
                    stages[stage] = {"status": "available"}
                    return result
                except Exception as error:
                    stages[stage] = {"status": "refused", "reason": str(error)[:1500]}
                    return None

            generated = run(
                "generation",
                "generate_training",
                {
                    "request_json": preset["request_json"],
                    "seed": 0,
                    "task_id": position,
                    "max_seconds": 60,
                    "max_bytes": 256 * 1024**2,
                },
            )
            if generated is not None:
                assert session.task is not None
                case["episode_id"] = session.task.episode_id
                case["recipe_version"] = json.loads(session.task.recipe_json)["recipe"]["version"]
                if stratum is not None:
                    receipt = generated["coverage_preview"]
                    assert receipt["stratum"] == stratum
                    assert int(receipt["position"]) == position
                    case["schedule_receipt"] = receipt
                trees = run(
                    "tree_inspection", "tree_workbench", {"indices": [0], "causal_limits": caps}
                )
                if trees is not None:
                    tree_view = trees["tree_workbench"]
                    stages["tree_inspection"].update(
                        status="available" if tree_view["trees"] else "unavailable",
                        trees=len(tree_view["trees"]),
                        notice=tree_view["notice"],
                        selection=tree_view.get("diagram_selection"),
                    )
                listing = run(
                    "response_inventory", "tree_response", {"row": 0, "causal_limits": caps}
                )
                if listing is not None:
                    view = listing["tree_response"]
                    stages["response_inventory"].update(
                        status="available" if view["components"] else "unavailable",
                        components=[item["name"] for item in view["components"]],
                        reason=view["unavailable"],
                    )
                    for i, component in enumerate(view["components"]):
                        baseline = component["baseline_input"][0]
                        sampled = run(
                            f"response_{i}",
                            "tree_response",
                            {
                                "row": 0,
                                "component": component["name"],
                                "axes": [
                                    {
                                        "index": 0,
                                        "low": baseline - 0.00001,
                                        "high": baseline + 0.00001,
                                    }
                                ],
                                "points": 3,
                                "causal_limits": caps,
                            },
                        )
                        if sampled is not None:
                            stages[f"response_{i}"].update(
                                component=component["name"],
                                samples=len(sampled["tree_response"]["grid"]),
                            )
                if name in ("soft-oblique-tree-cpu", "sampled-tree-extension-cpu"):
                    mechanism = run("compiled_mechanism", "mechanism", {"causal_limits": caps})
                    if mechanism is not None:
                        stages["compiled_mechanism"]["kind"] = mechanism.get("mechanism", {}).get(
                            "kind"
                        )
                    graph = run("compiled_graph", "graph", {"indices": [0], "causal_limits": caps})
                    if graph is not None:
                        stages["compiled_graph"]["nodes"] = len(graph["graph"].get("nodes", []))
                    run(
                        "compiled_curve",
                        "curve",
                        {
                            "feature": 0,
                            "anchor_row": 0,
                            "points": 3,
                            "bounds": [-0.1, 0.1],
                            "causal_limits": caps,
                        },
                    )
            case["seconds"] = round(time.monotonic() - started, 3)
            filename = f"{name}-{position}.json"
            (output / filename).write_text(json.dumps(case, indent=2) + "\n")
            summaries.append(
                {
                    "name": name,
                    "position": position,
                    "stratum": stratum,
                    "file": filename,
                    "statuses": {k: v["status"] for k, v in stages.items()},
                }
            )
            (output / "index.json").write_text(json.dumps(summaries, indent=2) + "\n")
            print(json.dumps(summaries[-1]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    audit(args.out, args.only)
