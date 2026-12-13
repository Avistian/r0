"""Offline regression fixture at the public inventory boundary, using the retained draws."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import pytest
from verify_split_profile import read, sha

from r0.modules.generation import TrainingMixture


def check(raw, library, refused, out, workers):
    if sha(refused) != "d3a77a249f4ce7d88a490a287a90f6cd239e8ba75cf0566b219f7bb5bd55a0e1":
        raise ValueError("unrecognized refusal ledger")
    plan = TrainingMixture("revised-split", core="official", feasible_wide=True)
    inputs = {r.address: read(raw / "64", r) for r in plan.inventory_requests(64)}
    result = plan.ranked_inventory(64, inputs, library=library, workers=workers)
    assert (
        result.recipe == plan.identity != TrainingMixture("revised-split", core="official").identity
    )
    with refused.open() as stream:
        original = list(csv.DictReader(stream))
    ids = set(result.delivered_addresses)
    assert len(ids) == 1008
    assert {3600000, 3600021} <= ids
    for row, draw in zip(original, result.draws, strict=True):
        assert (int(row["address"]), row["identity"], int(row["accepted"])) == (
            draw.address,
            draw.table.identity,
            draw.table.accepted,
        )
        if draw.address in ids:
            assert draw.table.accepted
            row["delivered"] = "1"
    assert Counter(
        (d.table.classification, d.operation == "native", d.family == "graph-augmented")
        for d in result.delivered
    ) == {
        (True, True, True): 264,
        (True, False, True): 96,
        (True, False, False): 294,
        (False, True, True): 240,
        (False, False, False): 114,
    }
    assert Counter(d.table.classification for d in result.delivered if d.table.x.shape[1] > 64) == {
        True: 6,
        False: 3,
    }
    with out.open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(original[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(original)
    # Negative fixture only. Removing the second eligible native wide response
    # must leave an impossible inventory, even with feasible reservations.
    x, y = inputs[3600021]
    inputs[3600021] = (x, y.copy())
    inputs[3600021][1].fill(0)
    with pytest.raises(ValueError, match="insufficient accepted proposals"):
        plan.ranked_inventory(64, inputs, library=library, workers=workers)
    print(result.recipe, sha(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "library", "refused", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    check(**vars(parser.parse_args()))
