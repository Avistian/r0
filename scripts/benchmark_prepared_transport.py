"""CPU-only archive versus compact transport measurement, with retained receipts.

Use --config run.json for the intended workload, or omit it for the small eight-stratum
engineering workload. This does not measure disk cold-cache throughput or GPU supply.
"""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

from r0.modules import delivery as d


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--storage-bytes", type=int, default=2**30)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a fresh evidence directory")
    manifest = (
        d.Manifest.from_document(json.loads(args.config.read_text())["manifest"])
        if args.config
        else d.build_manifest()
    )
    root = Path(__file__).resolve().parents[1] / "src" / "r0"
    identity = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        identity.update(path.relative_to(root).as_posix().encode() + b"\0")
        identity.update(path.read_bytes() + b"\0")
    options = dict(
        source_revision=identity.hexdigest(),
        learner_identity="transport-only-no-learner",
        storage_bytes=args.storage_bytes,
    )
    full, compact = args.out / "replay", args.out / "compact"
    replay = d.prepare_inventory(manifest, full, **options)
    exported = d.export_compact_inventory(manifest, full, compact, **options)
    timings = []
    # Alternate order; each repeat opens and verifies a fresh reader. OS caches
    # are not evicted. Initialization and consumption are measured separately.
    for repeat in range(3):
        cases = [
            ("replay", full, d.open_prepared_inventory),
            ("compact", compact, d.open_compact_inventory),
        ]
        for name, path, opener in cases if repeat % 2 == 0 else reversed(cases):
            started = time.monotonic()
            source = opener(manifest, path, **options)
            opened = time.monotonic()
            rows = []
            try:
                for spec in manifest.tasks:
                    before = time.monotonic()
                    (episode,) = source.next_batch()
                    source.acknowledge()
                    rows.append(
                        dict(
                            stratum=spec.stratum,
                            seconds=time.monotonic() - before,
                            rows=len(episode.context) + len(episode.queries),
                            features=len(episode.features),
                        )
                    )
                finished = time.monotonic()
            finally:
                source.close()
            timings.append(
                dict(
                    transport=name,
                    repeat=repeat,
                    open_seconds=opened - started,
                    read_seconds=finished - opened,
                    tasks=rows,
                )
            )
    result = dict(
        source_revision=identity.hexdigest(),
        manifest=manifest.document(),
        replay=replay,
        compact=exported,
        timings=timings,
        scope=(
            "CPU transport only; warm OS cache; eight authored strata by default; "
            "no GPU or cold disk claim."
        ),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "transport.json").write_text(json.dumps(result, indent=2) + "\n")
    print("| Family | Generation ms/dataset | Replay bytes | Compact bytes |")
    print("| --- | ---: | ---: | ---: |")
    for name, row in replay["per_family"].items():
        print(
            f"| {name} | {1000 * row['generation_seconds'] / row['datasets']:.2f} | "
            f"{row['stored_bytes']} | {exported['per_family'][name]['bytes']} |"
        )
    for name in ("replay", "compact"):
        seconds = statistics.median(
            row["read_seconds"] for row in timings if row["transport"] == name
        )
        print(f"{name}: {seconds:.6f}s median consumption over {len(manifest.tasks)} datasets")
    print(f"Evidence: {args.out / 'transport.json'}")


if __name__ == "__main__":
    main()
