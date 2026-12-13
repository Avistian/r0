"""Small checks plus an optional offline conformance run on retained native arrays."""

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pytest
from prepare_public import prepare, selected
from verify_split_profile import sha

PAIR = "9e4853b99be20a693e27deea2315871ad0c06bbb3dbe40a8ce56bba8b447e7ae"


class Preparation(unittest.TestCase):
    def test_delivery_keeps_proposal_order(self):
        draws = [SimpleNamespace(address=i) for i in [3, 10, 7, 1]]
        inventory = SimpleNamespace(draws=draws, delivered_addresses=(1, 3, 7))
        assert [r.address for r in selected(inventory)] == [3, 7, 1]

    def test_missing_source_leaves_no_ready_directory(self):
        with tempfile.TemporaryDirectory() as root:
            base = Path(root)
            with pytest.raises(FileNotFoundError):
                prepare(base, base / "library", base / "out", 48, 1)
            assert not (base / "out/ready").exists()


def verify(raw, fresh, library, out):
    out.mkdir()
    pair = out / "pair"
    prepare(raw, library, pair, 48, 2)
    folder = pair / "ready"
    path = folder / "schedule.json"
    if sha(path) != PAIR:
        raise ValueError("publication differs from the frozen pair")
    manifest = json.loads(path.read_bytes())
    for task in manifest["tasks"]:
        payload = folder / (task["identity"] + ".npz")
        if payload.stat().st_size != task["size"] or sha(payload) != task["sha256"]:
            raise ValueError("payload differs from the frozen pair")
    print("48 and 49 matched", PAIR, flush=True)
    refused = out / "refused"
    with pytest.raises(ValueError, match="insufficient accepted proposals"):
        prepare(fresh, library, refused, 64, 2)
    if (refused / "ready").exists():
        raise ValueError("published a refused block")
    print("64 refused without publication")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "fresh", "library", "out"):
        parser.add_argument(key, type=Path)
    verify(**vars(parser.parse_args()))
