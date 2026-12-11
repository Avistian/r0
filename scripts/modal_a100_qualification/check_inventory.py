"""Check actual prepared task dimensions against the frozen learner before GPU rental."""

import argparse
import json
from pathlib import Path

from r0.modules import delivery as d
from r0.modules import generation as g
from r0.modules.model import LearnerConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run = json.loads(args.config.read_text())
    manifest = d.Manifest.from_document(run["manifest"])
    model = LearnerConfig(**run["training"]["model"])
    rows = []
    for spec in manifest.tasks:
        (task,) = tuple(g.load_group(args.inventory / "tasks" / f"{spec.identity}.zip"))
        context, queries, features, classes = (
            len(task.context_indices),
            len(task.query_indices),
            task.inputs.shape[1],
            len(task.classes),
        )
        if (
            context > model.max_context
            or queries > model.max_queries
            or features > model.max_features
            or classes > model.max_classes
        ):
            raise ValueError(f"prepared task {spec.identity} exceeds the frozen learner dimensions")
        rows.append(
            {
                "key": spec.identity,
                "context_rows": context,
                "query_rows": queries,
                "features": features,
                "classes": classes,
            }
        )
    with args.out.open("x") as handle:
        handle.write(
            json.dumps(
                {
                    "status": "ADMITTED_DIMENSIONS",
                    "tasks": rows,
                    "scope": "Actual shapes only; GPU fit and throughput NOT_MEASURED",
                },
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
