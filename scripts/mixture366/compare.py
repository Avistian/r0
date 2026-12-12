"""External decision oracle on matched context inputs and independent native replay."""

import argparse
import json
from pathlib import Path

import torch
from measure import raw
from upstream import install

from r0.modules.generation import mixture_numeric


def compare(source, root):
    install(source)
    from tabicl.prior._dataset import should_filter
    from tabicl.prior.graph_lib._config import PriorConfig

    config = PriorConfig(remove_trivial_datasets=False, filter_unpredictable_datasets=True)
    mismatches = []
    replay = []
    for i in range(60):
        info, table = raw(root, "reference", i)
        n = table.context
        prediction = should_filter(
            torch.tensor(mixture_numeric(table.x[:n], n)),
            torch.tensor(table.y[:n]),
            config,
            is_classif=table.classification,
        )
        if bool(prediction) == table.accepted:
            mismatches.append(i)
        if i < 10:
            other = json.loads((root / "repeat1" / f"{i:05d}.json").read_bytes())
            if info["sha256"] != other["sha256"]:
                replay.append(i)
    print(
        json.dumps(
            dict(
                contexts=60,
                filter_disagreements=mismatches,
                replays=10,
                native_digest_disagreements=replay,
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    compare(args.source, args.root)
