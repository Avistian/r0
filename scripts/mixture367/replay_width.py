"""Public CPU admission check. Source acknowledgements only, no training or selection."""

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import torch

from r0.modules.delivery import open_prepared_mixture
from r0.modules.model import LearnerConfig, pack_input


def sha(b):
    return hashlib.sha256(b).hexdigest()


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def read(path):
    return json.loads(path.read_bytes())


def verify(o, base, arm, first, config, output):
    history = arm == "history"
    if history:
        p = base / f"h{first}"
        folder = p / "history/ready"
        receipt = rows(p / "receipts.csv")[0]
        recipe = "8c371d68d38acdb6d694cf3ca6701a77c326f4ed78df5429808d03b491fba726"
    elif arm == "nine":
        p = base / f"n{first}"
        folder = p / "ready"
        receipt = read(p / "published.json")
        recipe = "037d2309a974b92a810a258d5e4b4c46df8db234703420ec949902845d6522c4"
    else:
        folder = o / f"split-final-{first}/ready"
        receipt = next(
            r for r in rows(o / "split-receipts/receipts.csv") if int(r["first"]) == first
        )
        recipe = "e1feb6564b924bcb94a39b8fa75eb656c872f22059505921deffab4a2fcb8d3f"
    root = output / f"check-{arm}-{first}"
    root.mkdir()
    schedule = receipt["schedule"]
    assert int(receipt["first"]) == first
    assert sum(p.stat().st_size for p in folder.iterdir()) == int(receipt["occupied"])
    ledger = base / "ledger/ledgers.csv"
    assert (
        sha(ledger.read_bytes())
        == "213f329f37817d9c0b0d213907af7cdbbdb9d3792601c1d8c876c1947574cab5"
    )
    index = o / "paired-reserved-summary/sources.json"
    assert (
        sha(index.read_bytes())
        == "756645cbe86b9b5bd3e0298928f704107efc3740722d0c4c19571e38c4e320a3"
    )
    ids = []
    for j in [first, first + 1]:
        rel = f"history{j}/primary-delivery.csv" if history else f"paired{j}/{arm}-delivery.csv"
        path = o / rel
        pin = (
            next(r["ledger"] for r in rows(ledger) if int(r["block"]) == j)
            if history
            else read(index)[rel]
        )
        assert sha(path.read_bytes()) == pin
        ids.extend(r["identity"] for r in rows(path) if r["delivered"] == "1")
    assert len(set(ids)) == len(ids) == 2016
    consumed = []
    count = Counter()
    widths = []
    refusals = []
    state = None
    default = LearnerConfig.a100(scale="small")
    for i in [0, 1]:
        reader = open_prepared_mixture(
            folder,
            schedule_sha256=schedule,
            recipe_sha256=recipe,
            storage_bytes=2**30 if history else 600 * 2**20,
            consumption_out=root / str(i),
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
                if not i and reader.cursor == 1000:
                    state = reader.state_dict()
                    assert state["cursor"] == 1000
                    break
                for e in batch:
                    assert len(e.query_ids) == 410
                    assert e.context_count == 614
                    view = e.predictor_view()
                    count["reg" if not view.classes else "clf"] += 1
                    width = len(view.features)
                    widths.append(width)
                    if width > default.max_features:
                        try:
                            pack_input(view, default, torch.device("cpu"))
                        except ValueError as exc:
                            if "feature caps" not in str(exc):
                                raise
                        else:
                            raise ValueError("default unexpectedly accepted wide input")
                    try:
                        packed = pack_input(view, config, torch.device("cpu"))
                    except ValueError as exc:
                        if width <= config.max_features or "feature caps" not in str(exc):
                            raise
                        refusals.append(
                            dict(position=len(consumed), identity=e.episode_id, width=width)
                        )
                    else:
                        assert packed.numeric.shape == (1024, width)
                        assert torch.isfinite(packed.numeric).all()
                    consumed.append(e.episode_id)
                reader.acknowledge()
        finally:
            reader.close()
    assert consumed == ids
    assert count == ({"clf": 1344, "reg": 672} if history else {"clf": 1308, "reg": 708})
    assert not refusals
    record = dict(
        arm=arm,
        first=first,
        recipe=recipe,
        schedule=schedule,
        sequence=sha(json.dumps(ids).encode()),
        bytes=int(receipt["occupied"]),
        classification=count["clf"],
        regression=count["reg"],
        targets=len(ids) * 410,
        minimum=min(widths),
        maximum=max(widths),
        over128=sum(w > 128 for w in widths),
        over256=sum(w > 256 for w in widths),
        packed=len(ids) - len(refusals),
        refused=len(refusals),
    )
    (root / "check.json").write_text(
        json.dumps(dict(record=record, refusals=refusals), indent=2) + "\n"
    )
    print(arm, first, record["packed"], len(refusals), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for this replay")
    o, base = map(Path, sys.argv[1:3])
    arm = sys.argv[3]
    assert arm in ("primary", "nine", "history")
    config = LearnerConfig.a100(scale="small", max_features=512)
    output = Path(sys.argv[4])
    output.mkdir(parents=True, exist_ok=True)
    for j in range(48, 64, 2):
        verify(o, base, arm, j, config, output)
