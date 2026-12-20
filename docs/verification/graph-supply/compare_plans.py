"""Cross-check the three complete shape plans without generating an example."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from graph_supply.curriculum import Layout


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def verify(reference, balanced, training):
    check(
        digest(reference) == "181b19ee8b37511531c4d5ffb5aae333104152efa980fc37637f82662081a05a",
        "unexpected base inventory",
    )
    streams = [map(json.loads, b.splitlines()) for b in (reference, balanced, training)]
    layout = Layout((49_057_200, 822_400, 120_400), 3670001)
    output = []
    for window, base, roles, measured in zip(layout.windows(), *streams, strict=True):
        stage = window.stage
        if not output or output[-1]["stage"] != stage:
            output.append(
                dict(
                    stage=stage,
                    tables=0,
                    windows=0,
                    rare=0,
                    role_digests=0,
                    batch_digests=0,
                    first_block=0,
                    max_page_bytes=0,
                    base_sha256=digest(reference),
                    balanced_sha256=digest(balanced),
                    training_sha256=digest(training),
                )
            )
        item = output[-1]
        check(
            (base["index"], base["stage"], base["first"], base["tables"], base["seed"])
            == (window.index, stage, window.first, window.count, window.seed),
            "inconsistent window",
        )
        expected = dict(base)
        case = window.case(recipe="C128M6", balanced=True)
        if stage != "A":
            role = case.role
            tags = [role(i) for i in range(window.count)]
            commitment = {
                "shape": base["shape_sha256"],
                "roles": tags,
                "version": "graph-supply-long-balance-v1",
            }
            expected["shape_sha256"] = digest(
                json.dumps(commitment, sort_keys=True, separators=(",", ":")).encode()
            )
            expected["rare"] = sum(tag == "rare" for _, _, tag in tags)
        check(roles == expected, "balance changed the original shape or failed its role hash")
        batch = measured.pop("first_block_tables")
        key = measured.pop("shape_sha256")
        original = expected.pop("shape_sha256")
        check(
            len(bytes.fromhex(key)) == 32 and key not in (original, base["shape_sha256"]),
            "missing batch policy identity",
        )
        check(measured == expected, "batch policy changed the workload")
        check(batch == 0, "a measured batch occurred in the planning trace")
        item["windows"] += 1
        item["tables"] += base["tables"]
        item["rare"] += roles["rare"]
        item["role_digests"] += int(original != base["shape_sha256"])
        item["batch_digests"] += 1
        item["first_block"] += batch
        item["max_page_bytes"] = max(item["max_page_bytes"], base["max_page_bytes"])
    check([x["rare"] for x in output] == [8_241_610, 147_530, 21_599], "unexpected quotas")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "balanced", "training", "result"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    rows = verify(*(p.read_bytes() for p in (args.reference, args.balanced, args.training)))
    with args.result.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
