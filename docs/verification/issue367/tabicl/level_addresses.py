"""Confirm graph address separation for both the pilot and its disjoint smoke test."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import level_pilot as pilot
import scale_binary
from official_reference import no_network

HISTORIES = "753f89aa718934bd4a740d3fe4430fa2d67302cfa192a32d76905a8618aae934"
SLOTS = "194c516b5afc5b8b237f647865f3c392856e511067822f7e9d515860b363bcc4"
SEEDS = "8402bfb60ad25eb90d4ce505b7949a631eaf8013f95b9490b6a16f39d71e571f"


def digest(values):
    return hashlib.sha256(json.dumps(sorted(values), separators=(",", ":")).encode()).hexdigest()


def verify(root):
    histories, slots, seeds = [], set(), set()
    rows = 0
    for folder in [*root.glob("graph-*"), root / "supplement"]:
        for path in folder.rglob("selection.jsonl"):
            raw = path.read_bytes()
            histories.append(hashlib.sha256(raw).hexdigest())
            for line in raw.splitlines()[1:]:
                q = json.loads(line)["request"]
                slot, attempt = q["slot"], q["attempt"]
                if not 0 <= attempt < 256 or q["seed"] != 604000000 + 256 * slot + attempt:
                    raise ValueError("unrecognized historical address")
                slots.add(slot)
                seeds.add(q["seed"])
                rows += 1
    if tuple(map(digest, (histories, slots, seeds))) != (HISTORIES, SLOTS, SEEDS):
        raise ValueError("different source history")
    reserved = {
        pilot.coverage_policy.BASE + i for i in scale_binary.requests() + scale_binary.pilot()
    }
    full, smoke = (pilot.positions(flag) for flag in (False, True))
    proposed = set()
    for i in full + smoke:
        for attempt in range(pilot.ATTEMPTS):
            requests = [policy(i, attempt) for policy in pilot.MODES.values()]
            slot = pilot.coverage_policy.BASE + i
            seed = 604000000 + 256 * slot + attempt
            if any(q.seed != seed or q.slot != slot or q.attempt != attempt for q in requests):
                raise ValueError("unexpected proposal address")
            proposed.add(slot)
    if (
        len(reserved) != 3016
        or reserved & slots
        or (len(full), len(smoke), len(proposed)) != (96, 5, 101)
        or proposed & (slots | reserved)
    ):
        raise ValueError("repeated graph addresses")
    info = pilot.header(False)
    return dict(
        archive=info["archive"],
        versions=info["versions"],
        code={**info["code"], "scale_binary.py": pilot.sha(Path(scale_binary.__file__))},
        historical=dict(
            files=len(histories),
            rows=rows,
            slots=len(slots),
            seeds=len(seeds),
            ledgers_sha256=HISTORIES,
            slots_sha256=SLOTS,
            seeds_sha256=SEEDS,
        ),
        reserved_binary=dict(count=len(reserved), slots_sha256=digest(reserved)),
        pilot_and_smoke=dict(count=len(proposed), slots_sha256=digest(proposed)),
    )


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.root)
    with args.out.open("x") as stream:
        print(json.dumps(report, sort_keys=True, indent=2), file=stream)
    print("verified", pilot.sha(args.out))
