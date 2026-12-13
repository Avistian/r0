"""Check public CPU packing in proposal order across one interrupted pair."""

import hashlib
import json
import sys
from pathlib import Path

import torch

from r0.modules.delivery import open_prepared_mixture
from r0.modules.model import LearnerConfig, pack_input


def run():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    root = Path(sys.argv[1])
    first = int(sys.argv[2])
    assert first in range(70, 86, 2)
    config = LearnerConfig(
        **json.loads(
            (
                Path(__file__).resolve().parents[2]
                / "docs/verification/issue366/search/strata/paired-results/prepared/capacity.json"
            ).read_text()
        )["model"]
    )
    recipe = "e1feb6564b924bcb94a39b8fa75eb656c872f22059505921deffab4a2fcb8d3f"
    folder = root / f"ready{first}" / "ready"
    schedule = hashlib.sha256((folder / "schedule.json").read_bytes()).hexdigest()
    assert schedule == json.loads((folder.parent / "published.json").read_text())["schedule"]
    ids = []
    for j in (first, first + 1):
        path = root / "audit" / str(j)
        files = json.loads((path / "result.json").read_text())["files"]
        for filename in ("candidate.jsonl", "decisions.json"):
            assert hashlib.sha256((path / filename).read_bytes()).hexdigest() == files[filename]
        chosen = json.loads((path / "decisions.json").read_text())["original"]
        assert chosen["recipe"] == recipe
        addresses = set(chosen["addresses"])
        draws = [json.loads(line) for line in (path / "candidate.jsonl").read_text().splitlines()]
        ids.extend(r["identity"] for r in draws if r["address"] in addresses)
    assert len(ids) == len(set(ids)) == 2016
    out = root / f"read{first}"
    out.mkdir()
    accepted = []
    widths = []
    state = None
    for i in range(2):
        reader = open_prepared_mixture(
            folder,
            schedule_sha256=schedule,
            recipe_sha256=recipe,
            storage_bytes=600 * 2**20,
            consumption_out=out / str(i),
            workers=i + 1,
            batch_datasets=8,
            prefetch=4,
        )
        try:
            if i:
                assert state is not None
                reader.restore(state)
            while reader.cursor < len(ids):
                batch = reader.next_batch()
                assert [e.episode_id for e in batch] == ids[reader.cursor : reader.cursor + 8]
                if i == 0 and reader.cursor == 1000:
                    state = reader.state_dict()
                    break
                for e in batch:
                    assert len(e.query_ids) == 410
                    assert e.context_count == 614
                    packed = pack_input(e.predictor_view(), config, torch.device("cpu"))
                    widths.append(len(packed.view.features))
                    assert torch.isfinite(packed.numeric).all()
                    accepted.append(e.episode_id)
                reader.acknowledge()
        finally:
            reader.close()
    assert accepted == ids
    record = dict(
        recipe=recipe,
        schedule=schedule,
        sequence=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        episodes=len(ids),
        targets=410 * len(ids),
        min_width=min(widths),
        max_width=max(widths),
        over128=sum(w > 128 for w in widths),
        over64=sum(w > 64 for w in widths),
    )
    (out / "result.json").write_text(json.dumps(record, indent=2) + "\n")
    print(record)


if __name__ == "__main__":
    run()
