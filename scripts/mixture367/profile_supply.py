"""Time CPU reads and packing on the 800-task probe prefix. No trainer or submission."""

import argparse
import json
import time
from pathlib import Path

import torch

if __package__:
    from . import pilot, pilot_metrics
else:
    import pilot
    import pilot_metrics


def measure(root, packet, tasks, folder, config, mode):
    if mode not in ("read", "pack"):
        raise ValueError("unknown CPU measurement")
    clock = time.perf_counter
    start = clock()
    source = pilot.open_source(root, packet, folder, 4)
    opened = clock()
    packing = getting = ack = 0.0
    try:
        for step in range(200):
            before = clock()
            batch = source.next_batch()
            fetched = clock()
            if len(batch) != 4:
                raise ValueError("incomplete batch")
            for i, episode in enumerate(batch):
                if (
                    episode.episode_id != tasks[step * 4 + i]["identity"]
                    or episode.context_count != 3072
                    or len(episode.query_ids) != 1024
                ):
                    raise ValueError("unexpected delivery or split")
                if mode == "pack":
                    view = episode.predictor_view()
                    packed = pilot.model.pack_input(view, config, torch.device("cpu"))
                    if packed.numeric.shape != (4096, len(view.features)):
                        raise ValueError("unexpected packed shape")
            prepared = clock()
            source.acknowledge()
            end = clock()
            getting += fetched - before
            packing += prepared - fetched
            ack += end - prepared
        if source.state_dict()["cursor"] != 800:
            raise ValueError("incomplete prefix")
        result = dict(
            arm=packet["arm"],
            mode=mode,
            opening=opened - start,
            seconds=end - opened,
            tables_s=800 / (end - opened),
            getting=getting,
            packing_and_checks=packing,
            ack=ack,
            wait=sum(r["wait_seconds"] for r in source.measurements),
        )
    finally:
        source.close()
    result["events"] = pilot.sha(folder / "events.jsonl")
    return result


def profile(root, pins, out):
    if set(pins) != set(pilot.RETAINED_ARMS):
        raise ValueError("need a publication digest for every arm")
    order = list(pins)
    config = pilot.settings(36701, probe=True, seconds=1800, memory_gib=64).model
    out.mkdir()
    with (out / "reader.jsonl").open("x") as stream:
        for repeat in range(3):
            for j, name in enumerate(order[repeat:] + order[:repeat]):
                pool = root / name / "pool"
                packet = pilot.validate(pool, pins[name])
                if packet["arm"] != name or packet["seed"] != 36701:
                    raise ValueError("wrong S1 pool")
                tasks = json.loads((pool / "ready/schedule.json").read_bytes())["tasks"]
                if not repeat:
                    work = pilot.forward_work(pool / "selection.jsonl", config, 10000)
                    stats = {
                        str(count): pilot_metrics.demand(work[:count])
                        for count in (800, 1600, 2500, 5000, 7500, 10000)
                    }
                    with (out / f"{name}.json").open("x") as report:
                        print(
                            json.dumps(
                                dict(
                                    publication=pins[name], prefixes=stats, launch_authorized=False
                                ),
                                allow_nan=False,
                                indent=2,
                            ),
                            file=report,
                        )
                modes = ("read", "pack") if (j + repeat) % 2 == 0 else ("pack", "read")
                for mode in modes:
                    folder = out / f"{name}-{repeat}-{mode}"
                    row = measure(pool, packet, tasks, folder, config, mode)
                    row.update(repeat=repeat, publication=pins[name])
                    print(json.dumps(row, sort_keys=True, allow_nan=False), file=stream, flush=True)
                    print(name, mode, repeat, round(row["tables_s"], 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--pins", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    profile(args.root, json.loads(args.pins.read_bytes()), args.out)
