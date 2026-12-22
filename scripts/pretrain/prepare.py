"""Generate and verify one complete training schedule locally, without any paid work."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

from . import forecast, inventory, locks, plan, segments


def read(path, total):
    layout = plan.select(total)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 2 << 20:
        raise ValueError("invalid inventory file")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != locks.WINDOWS[total]:
        raise ValueError("unapproved training inventory")
    records = [json.loads(line) for line in data.splitlines()]
    for w, record in zip(layout.windows(), records, strict=True):
        if any(record[k] != v for k, v in inventory.row(w, record["shape_sha256"]).items()):
            raise ValueError("invalid window in inventory")
    for s in "ABC":
        locks.verify(total, s, [r["shape_sha256"] for r in records if r["stage"] == s])
    return records


def measure(total, w):
    return inventory.measure(plan.select(total), w)


def build(out, total, jobs):
    layout = plan.select(total)
    out.mkdir(parents=True, exist_ok=False)
    path = out / "windows.jsonl"
    with path.open("x") as f, ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, r in enumerate(pool.map(measure, repeat(total), layout.windows(), chunksize=3)):
            f.write(json.dumps(r, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
            if i % 100 == 0:
                print(
                    f"stage=planning phase={r['stage']} window={i} scheduled={r['first']}/{total}",
                    flush=True,
                )
    records = read(path, total)
    calls = list(segments.partition(records))
    (out / "segments.jsonl").write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in calls)
    )
    result = dict(
        version=plan.VERSION,
        calls=len(calls),
        planned_reservations_usd=str(segments.maximum(calls)),
        tables=total,
        inventory_sha256=locks.WINDOWS[total],
        stage_sha256=locks.SHAPES[total],
        status="PLAN_ONLY",
        **forecast.summarize(records),
    )
    (out / "plan.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for s in result["stages"]:
        print(
            f"phase={s['stage']} tables={s['tables']} mean_rows={s['mean_rows']:.1f} "
            f"mean_features={s['mean_features']:.2f} exact_60k_512={s['exact']} "
            f"modeled_usd={s['base_usd']:.2f}"
        )
    print(
        f"stage=planning status=PLAN_ONLY tables={total} modeled_usd={result['base_usd']:.2f} "
        f"stress_usd={result['stress_usd']:.2f} at_30pct_usd={result['at30_usd']:.2f} "
        f"planned_reservations_usd={segments.maximum(calls):.2f}"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", required=True, type=int, choices=plan.TOTALS)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--jobs", default=4, type=int, choices=range(1, 7))
    args = parser.parse_args(argv)
    build(args.out, args.tables, args.jobs)


if __name__ == "__main__":
    main()
