"""Execute notebook Python cells locally; retain outputs without simulating Colab."""

import argparse
import contextlib
import io
import json
from pathlib import Path


def main(path: Path, out: Path) -> None:
    notebook = json.loads(path.read_text())
    namespace = {"__name__": "__main__"}
    results = []
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            exec(compile("".join(cell["source"]), f"{path}:cell-{index}", "exec"), namespace)
        results.append(dict(cell=index, stdout=stream.getvalue(), status="EXECUTED_LOCAL"))
    out.mkdir(parents=True, exist_ok=False)
    (out / "execution.json").write_text(
        json.dumps(
            dict(
                cells=results,
                notebook=str(path),
                artifacts=str(namespace["OUT"]),
                hosted_colab="NOT_RUN",
                browser_rendering="NOT_RUN",
            ),
            indent=2,
        )
        + "\n"
    )
    print(json.dumps({"cells": len(results), "artifacts": str(namespace["OUT"])}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path, default=Path("notebooks/learner.ipynb"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main(args.notebook, args.out)
