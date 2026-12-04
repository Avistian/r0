"""Create genuine fitted-source archives for a fresh Explorer browser qualification."""

import argparse
import hashlib
import json
from pathlib import Path

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.explorer import ExplorerSession


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    directory = root / "fitted-chain-fixtures"
    directory.mkdir(parents=True, exist_ok=False)
    examples = ExplorerSession(root).request("construction_examples", {})["examples"]
    selections = (
        ("fitted-functional-causal-v1", "Fitted structural tree: dt"),
        ("sampled-fitted-functional-causal-v1", "Sampled fitted parameters: dt regression (r0)"),
        (
            "population-fitted-functional-causal-v1",
            "Population fit: support-only dt regression (r0)",
        ),
        (
            "sampled-population-fitted-functional-causal-v1",
            "Sampled population: support-only dt regression, pinned depth/count (r0)",
        ),
        ("xgboost-fitted-functional-causal-v1", "XGBoost shared-vector fit: reg:squarederror"),
        ("sampled-xgboost-functional-causal-v1", "XGBoost sampled depth/count (pinned law)"),
    )
    sources: list[dict[str, object]] = []
    for index, (version, name) in enumerate(selections):
        controls = json.loads(json.dumps(examples[name]))
        controls["skeleton"]["task"].update(rows=16, context_rows=8)
        source = g.GraphConstruction(json.dumps(controls), 11).build(
            p.CausalLimits(), episode_seed=37, task_id=41
        )
        if source.version != version:
            raise ValueError(f"Fixture version differs: {source.version} != {version}")
        task = p.generate_task(source, seed=43, task_id=47)
        archive = directory / f"source-{index}.zip"
        g.save_group(archive, [(47, task)], max_bytes=8 * 1024**2)
        sources.append(
            {
                "version": version,
                "preset": name,
                "archive": str(archive.relative_to(root)),
                "task_id": "47",
                "seed": "43",
                "episode_id": task.episode_id,
                "source_record_sha256": hashlib.sha256(task.recipe_json.encode()).hexdigest(),
            }
        )
    manifest = root / "fitted-chain-fixtures.json"
    manifest.write_text(json.dumps({"sources": sources, "support": sources[2]}, indent=2) + "\n")
    print(manifest)


if __name__ == "__main__":
    main()
