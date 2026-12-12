"""Reconstruct retained proposals on common addresses. Never select from benchmark scores."""

import json
from itertools import product

import numpy as np
from confirm import digest
from difficulty_draw import DISCOVERY, FRESH
from difficulty_search import CODES, compose, load
from portfolio import ledger
from response import FAMILIES
from robust_search import CENSUS, grid
from robust_search import compose as robust_compose
from robust_search import load as robust_load
from robust_tasks import split

PANELS = (*DISCOVERY, *FRESH)
VISIBLE = tuple("".join(c) for c in product("012345", repeat=5))


def variations(old, crossed, visible):
    positions = [i for i, (_, _, mode) in enumerate(crossed) if mode == "narrow"]
    patches = dict(zip(positions, visible, strict=True))
    arms = [[] for _ in range(6)]
    for i, (base, (changed, _, _)) in enumerate(zip(old, crossed, strict=True)):
        same, four = patches.get(i, (base, base))
        for arm, r in zip(
            arms,
            (
                base,
                base if i in patches else changed,
                same,
                same if i in patches else changed,
                four,
                four if i in patches else changed,
            ),
            strict=True,
        ):
            if (r["address"], r["sha256"], r["family"]) != (
                base["address"],
                base["sha256"],
                base["family"],
            ):
                raise ValueError("unpaired arm")
            arm.append(r)
    return arms


def assemble(arms, code):
    if code not in VISIBLE:
        raise ValueError("unexpected policy")
    laws = dict(zip(FAMILIES[1:-1], map(int, code), strict=True))
    return [arms[laws.get(r["family"], 0)][j] for j, r in enumerate(arms[0])]


def retained(folder, seed):
    file = folder / f"{seed}.jsonl"
    if digest(file) != json.loads(file.with_suffix(".json").read_bytes())["sha256"]:
        raise ValueError("changed paired decisions")
    return ledger(file)


def candidates(root, prior, seed):
    anchor, baseline, pools = load(root, prior, seed)
    data = retained(root / "crossed", seed)
    arms = variations(compose(pools, "0000000"), data, retained(root / "visible", seed))

    def iterate():
        yield "native", baseline
        yield "features", [r[0] for r in data]
        yield "noise", [r[1] for r in data]
        for code in VISIBLE:
            yield "visible/" + code, assemble(arms, code)
        for code in CODES[1:]:
            yield "difficulty/" + code, compose(pools, code)
        if seed in DISCOVERY or (root / str(seed) / "variants.jsonl").exists():
            bank = root if seed in FRESH else prior / "next" if seed == 36740 else prior
            _, _, variants = robust_load(bank, seed, {**DISCOVERY, **FRESH})
            for key in CENSUS:
                for code in grid():
                    name = key + "/" + code
                    if name != "none/2212110":
                        yield name, robust_compose(variants, name)
            yield (
                "split",
                split(
                    robust_compose(variants, "balanced6/2201210"),
                    robust_compose(variants, "plus6/0011112"),
                ),
            )

    return anchor, iterate()


def matrices(root, prior, seed):
    anchor, items = candidates(root, prior, seed)
    refs = {}
    pool = []
    names = []
    data = []
    for name, rows in items:
        names.append(name)
        indices = []
        for r in rows:
            key = id(r)
            if key not in refs:
                refs[key] = len(pool)
                pool.append(r)
            indices.append(refs[key])
        data.append(np.asarray(indices, dtype=np.int32))
    return anchor, names, pool, np.stack(data)
