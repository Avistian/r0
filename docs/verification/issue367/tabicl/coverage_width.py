"""Generate wide multiclass and regression examples at disjoint supplemental addresses."""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def positions(part):
    if type(part) is not int or part not in (0, 1):
        raise ValueError("unexpected part")
    # Each start covers two adjacent tasks, one multiclass and one regression.
    first = 480 + part * 1536
    return [block + offset for block in range(first, first + 1536, 24) for offset in (19, 22)]


def generate(args):
    import coverage_draw

    starts = positions(args.part)
    args.out.mkdir(exist_ok=False)
    for count, i in enumerate(starts, 1):
        item = argparse.Namespace(
            upstream=args.upstream, out=args.out / str(i), start=i, stop=i + 2, attempts=128
        )
        coverage_draw.run(item)
        print(f"part={args.part} pairs={count}/{len(starts)}", flush=True)


if __name__ == "__main__":
    project = HERE.parents[3]
    sys.path[:0] = [
        str(HERE),
        str(project / "scripts/mixture366"),
        str(project / "scripts"),
        str(project / "scripts/mixture367"),
        str(project / "src"),
    ]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--part", type=int, required=True)
    generate(parser.parse_args())
