"""Supply the two missing catalogue panels using existing raw inputs, without new draws of X."""

import argparse
import json
import multiprocessing as mp
import warnings
from pathlib import Path

from difficulty_draw import FRESH
from robust_control import SOURCE, generate
from robust_draws import read, variants
from screen import schedule


def extend(root, out):
    out.mkdir()
    for name in ("crossed", "visible"):
        (out / name).symlink_to((root / name).resolve(), target_is_directory=True)
    (out / "profiles.json").symlink_to((root / "profiles.json").resolve())
    generate(out, FRESH)
    with mp.get_context("fork").Pool(6) as pool:
        for seed, offset in FRESH.items():
            dest = out / str(seed)
            for name in ("anchor.jsonl", "baseline.jsonl", "choices.jsonl"):
                (dest / name).symlink_to((root / str(seed) / name).resolve())
            jobs = ((root, *j) for j in schedule(SOURCE / "incumbent.json", offset))
            with (dest / "variants.jsonl").open("x") as stream:
                for record in pool.imap(variants, jobs, chunksize=4):
                    print(json.dumps(record, allow_nan=False), file=stream)
            read(dest, offset)
            print(seed, "variants", flush=True)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    extend(args.root, args.out)
