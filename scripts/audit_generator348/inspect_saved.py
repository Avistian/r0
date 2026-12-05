"""Inspect one retained archive per family without regenerating or filtering it."""

import json
import sys
from pathlib import Path

import torch

from r0.modules import generation as g
from r0.modules.generation.lib.network_graph import network_graph


def main():
    root, destination = map(Path, sys.argv[1:])
    torch.set_num_threads(1)
    with destination.open("x") as output:
        for folder in sorted((root / "jobs").iterdir()):
            job = json.loads((folder / "job.json").read_text())
            archives = sorted(folder.glob("*/task.zip"))
            if not archives:
                continue
            archive = archives[0]
            row = {"job": job["id"], "family": job["family"], "archive": str(archive)}
            try:
                task = next(g.load_group(archive))
                record = json.loads(task.recipe_json)
                result = network_graph(
                    {
                        "archive": str(archive),
                        "task_id": record["task_id"],
                        "episode_id": task.episode_id,
                        "indices": [0],
                    }
                )
                row.update(status=result["status"], nodes=len(result["graph"]["nodes"]))
            except Exception as error:
                row.update(status="ERROR", error=str(error))
            output.write(json.dumps(row) + "\n")
            output.flush()
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
