"""Test upstream request reproducibility across Python hash seeds in fresh processes."""

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_origins import ARMS, SCRIPT, inventory, offline, sha


def run(args):
    sys.addaudithook(offline)
    sys.path.insert(0, str(SCRIPT))
    import upstream

    seed = os.environ.get("PYTHONHASHSEED")
    if seed not in ("0", "1") or sys.flags.ignore_environment:
        raise ValueError("use an explicit hash seed and enable environment variables")
    upstream.install(args.upstream.resolve())
    records, hashes = inventory(args.pool)
    chosen = []
    for arm in ARMS:
        small = [
            r for group in records.values() for r in group if r["arm"] == arm and r["width"] <= 32
        ]
        for block in range(86, 94):
            sample = sorted((r for r in small if r["block"] == block), key=lambda r: r["address"])[
                :3
            ]
            if len(sample) != 3:
                raise ValueError("expected three examples in each block and arm")
            chosen.extend(r["source_sha256"] for r in sample)
    answers = {}
    for key in dict.fromkeys(chosen):
        row = records[key][0]
        address = row["address"]
        with TemporaryDirectory(dir=args.out.parent) as tmp:
            upstream.produce((Path(tmp), address, 4096, 3072), widths=(row["width"],) * 4)
            data = json.loads((Path(tmp) / f"{address}.json").read_bytes())
            if not data.get("sha256"):
                raise ValueError("upstream failed to produce a comparison source")
            answers[key] = data["sha256"]
    report = dict(
        archive=upstream.ARCHIVE,
        hash_seed=int(seed),
        graph_order=list(set(["x", "y"])),
        selection=hashes,
        examples=len(chosen),
        matches=sum(key == answers[key] for key in chosen),
        distinct=len(answers),
        distinct_matches=sum(key == val for key, val in answers.items()),
        sample_sha256=sha("".join(chosen).encode()),
        replay_sha256=sha("".join(answers[key] for key in chosen).encode()),
    )
    with args.out.open("x") as stream:
        print(json.dumps(report, sort_keys=True), file=stream)
    print(report["graph_order"], report["distinct_matches"], report["distinct"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
