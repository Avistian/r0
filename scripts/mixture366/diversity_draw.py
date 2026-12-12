"""Generate two independent reference comparisons and paired responses for thinning."""

import argparse
import json
import multiprocessing as mp
import time
import warnings
from pathlib import Path

from confirm import digest
from diversity366 import RECIPES
from response import FAMILIES, native, response
from robust_control import SOURCE
from robust_draws import curved
from robust_report import save
from screen import observation, schedule, score

from r0.modules.generation import TrainingMixture

TEST = {36810: 62448, 36820: 66048}


def choices(job):
    bank, i, f, k = job
    pos = FAMILIES.index(f)
    result = []
    plan = TrainingMixture("reference", core="official")
    for recipe in RECIPES:
        law = recipe.split("/")[1][pos]
        if result and law == RECIPES[0].split("/")[1][pos]:
            result.append(result[0])
            continue
        start = time.monotonic()
        info, x, y = native(bank, i)
        if law == "2":
            y = curved(x, y, i, f)
        else:
            features, y = response(x, y, i, f, k)
            if law == "0":
                x = features
        result.append(observation(info, plan.observe(i, x, y), i, f, k, start))
    return result


def generate(root):
    with mp.get_context("fork").Pool(7) as workers:
        for seed, offset in TEST.items():
            dest = root / str(seed)
            dest.mkdir()
            for name in ("anchor", "baseline", "choices"):
                source = SOURCE / "incumbent.json" if name == "choices" else name
                jobs = ((root, *j) for j in schedule(source, offset))
                path = dest / f"{name}.jsonl"
                with path.open("x") as stream:
                    for record in workers.imap(
                        choices if name == "choices" else score, jobs, chunksize=4
                    ):
                        print(json.dumps(record, allow_nan=False), file=stream)
                print(seed, name, digest(path), flush=True)
            save(dest / "receipt.json", {p.name: digest(p) for p in dest.glob("*.jsonl")})


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    generate(parser.parse_args().root)
