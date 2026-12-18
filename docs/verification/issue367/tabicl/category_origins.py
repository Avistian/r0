"""Separate generated categories, explicit feature types and training-time recoding."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import replay_origins as origin
from context_study import read
from encoding_study import save
from mixture367 import mixture_schedule as schedules
from mixture367 import modal_reference, nominal, tabicl_train, training_windows
from paper_learning import SEEDS, location, name
from plan_mixtures import DRAWS
from replay_origins import sha

DOC = Path(__file__).parent
KEYS = {"C": "graph_category", "N": "graph_numeric", "?": "unresolved", "E": "equal_numeric"}


def cache(root, pool, letter, out):
    """Record the exact positions of recoded columns independently of the source replay."""
    tag = name(2500, letter)
    plan = read(location(root, tag) / "schedule.json")
    audit = read(DOC / f"treatments-{letter}.json")
    if schedules.digest(plan) != audit["schedules"]["2500"]:
        raise ValueError("unexpected treatment schedule")
    with out.open("x") as stream:
        for i, row in enumerate(plan["training"]):
            if row["block"] not in range(86, 94):
                raise ValueError("unexpected source block")
            x, _ = tabicl_train.sample(pool, row, plan["context"], plan["queries"])
            after = nominal.apply(x, i, "discrete-v1")
            types = "".join(
                "T" if a.kind == "categorical" else "R" if b.kind == "categorical" else "-"
                for a, b in zip(x.features, after.features, strict=True)
            )
            n = x.context_count
            if len(types) != row["active"] or n != 768:
                raise ValueError("mismatched feature count or context")
            values = np.where(x.tags[:n] > 0, x.values[:n], np.nan)
            z = np.sort(values, axis=0)
            counts = np.isfinite(z[0]).astype(int) + ((z[1:] != z[:-1]) & np.isfinite(z[1:])).sum(0)
            entry = dict(identity=row["identity"], observed=types, levels=counts.tolist())
            print(json.dumps(entry, sort_keys=True), file=stream)
            if (i + 1) % 500 == 0:
                print(f"seed={letter} verified={i + 1}/10000", flush=True)


def recover(key, mask, categories, result):
    source = result["provenance"]
    if (
        result["identity"] != key
        or result["observed"] != mask
        or len(source) != len(mask)
        or set(source) - {"C", "N"}
        or (categories is not None and source.count("C") != categories)
        or any(a not in (b, "?") for a, b in zip(mask, source, strict=True))
    ):
        raise ValueError("the two replays disagree about a transformed column")
    return source


def links(root, records, hashes, archive):
    path = root / "graph-rewrites.jsonl"
    script = DOC / "graph_rewrites.py"
    recipe = origin.SCRIPT.parent / "mixture367/pilot_recipe.py"
    keys = sorted(
        row["identity"]
        for group in records.values()
        for row in group
        if row["operation"] in ("masked", "narrow", "quantized", "tail")
    )
    expected = dict(
        selection=hashes,
        archive=archive,
        recipe=sha(recipe.read_bytes()),
        source=sha(script.read_bytes()),
        rows=len(keys),
    )
    with path.open() as stream:
        if json.loads(next(stream)) != expected or len(keys) != 839:
            raise ValueError("different transformed subset or code")
        allowed = {key: item for key, item in zip(keys, map(json.loads, stream), strict=True)}
    return allowed, sha(path.read_bytes())


def checked_masks(rank, keys, records, header, path, transformed):
    with path.open() as stream:
        current = json.loads(next(stream))
        expected = dict(header, shard=rank, requests=len(keys))
        if current != expected:
            raise ValueError("source replay provenance changed")
        for key, result in zip(keys, map(json.loads, stream), strict=True):
            group = records[key]
            if (
                result["source"] != key
                or set(result["delivered"]) != {r["identity"] for r in group}
                or not 0 <= result["categorical"] <= result["width"] <= group[0]["width"]
            ):
                raise ValueError("wrong physical source or coverage")
            for row in group:
                mask = result["delivered"][row["identity"]]
                if (
                    len(mask) != row["active"]
                    or set(mask) - {"C", "N", "?"}
                    or mask.count("C") > result["categorical"]
                    or mask.count("N") > result["width"] - result["categorical"]
                    or (
                        row["operation"] in ("native", "curved", "unmasked")
                        and ("?" in mask or len(mask) != result["width"])
                    )
                ):
                    raise ValueError("inconsistent source column map")
                history = mask
                if row["identity"] in transformed:
                    nc = None if row["operation"] == "narrow" else result["categorical"]
                    history = recover(row["identity"], mask, nc, transformed[row["identity"]])
                if (
                    "?" in history
                    or history.count("C") > result["categorical"]
                    or history.count("N") > result["width"] - result["categorical"]
                ):
                    raise ValueError("unresolved column origin")
                yield row, history, mask


def source_masks(root, pool, parts):
    sys.path.insert(0, str(origin.SCRIPT))
    import upstream

    records, files = origin.inventory(pool)
    header = dict(
        archive=upstream.ARCHIVE,
        source=sha(Path(origin.__file__).read_bytes()),
        generator=sha(Path(upstream.__file__).read_bytes()),
        selection=files,
        hash_seed=0,
        python="3.12.3",
        torch="2.15.0+cpu",
        numpy="2.5.5",
        parts=parts,
    )
    transformed, digest = links(root, records, files, upstream.ARCHIVE)
    paths = {"graph-rewrites.jsonl": digest}
    totals = {arm: Counter() for arm in origin.ARMS}
    masks = {}
    changed = {}
    for rank in range(parts):
        path = root / f"source-{rank}.jsonl"
        keys = sorted(records)[rank::parts]
        for row, mask, observed in checked_masks(rank, keys, records, header, path, transformed):
            key = row["identity"]
            if key in masks:
                raise ValueError("duplicate delivered table")
            masks[key] = mask
            arm = totals[row["arm"]]
            arm.update(tables=1, columns=len(mask), with_generated_category=int("C" in mask))
            arm.update(KEYS[c] for c in mask)
            if "?" in observed and row["operation"] == "narrow":
                arm.update(duplicate_value_columns_resolved_by_index=observed.count("?"))
            elif "?" in observed:
                indices = {j for j, c in enumerate(observed) if c == "?"}
                changed[key] = row["operation"], indices
                arm.update(f"{row['operation']}_from_{KEYS[mask[j]]}" for j in indices)
        paths[path.name] = sha(path.read_bytes())
    if len(records) != 18218 or len(masks) != 21716:
        raise ValueError("incomplete graph inventory")
    return masks, changed, dict(sources=len(records), delivered=totals, header=header, inputs=paths)


def level(k):
    if k <= 1:
        return "zero_or_one"
    if k == 2:
        return "two"
    if k <= 9:
        return "three_to_nine"
    if k <= 16:
        return "ten_to_sixteen"
    if k <= 32:
        return "seventeen_to_thirty_two"
    if k <= 256:
        return "thirty_three_to_256"
    return "above_256"


def summarize(root, letter, masks, altered):
    audit = read(DOC / f"treatments-{letter}.json")
    plan = read(location(root, name(2500, letter)) / "schedule.json")
    original, changed = (audit["inputs"][k] for k in ("2500", "combined"))
    if schedules.digest(plan) != audit["schedules"]["2500"] or audit["seed"] != SEEDS[letter]:
        raise ValueError("different training schedule")
    path = root / f"origin-inputs-{letter}.jsonl"
    counts = Counter()
    recoded = Counter()
    twice = Counter()
    levels = Counter()
    added = Counter()
    category_tables = Counter()
    tables = Counter()
    with path.open() as stream:
        for row, entry in zip(plan["training"], map(json.loads, stream), strict=True):
            key = row["identity"]
            coded = entry["observed"]
            equal = row["arm"] == "equal-weight"
            if (
                key != entry["identity"]
                or len(coded) != row["active"]
                or set(coded) - {"R", "T", "-"}
                or ("T" in coded and not equal)
            ):
                raise ValueError("bad training feature metadata")
            mask = "E" * len(coded) if equal else masks[key]
            tables.update(
                original_typed=int("T" in coded),
                changed_typed=int("T" in coded or "R" in coded),
                original_generated_or_typed=int("T" in coded or "C" in mask),
                changed_generated_or_typed=int("T" in coded or "C" in mask or "R" in coded),
            )
            operation, positions = altered.get(key, (None, ()))
            highest = 0
            for col, (meta, tag, count) in enumerate(
                zip(mask, coded, entry["levels"], strict=True)
            ):
                kind = "equal_category" if tag == "T" else KEYS[meta]
                if type(count) is not int or not 0 <= count <= 768:
                    raise ValueError("invalid number of observed levels")
                counts[kind] += 1
                if kind in ("graph_category", "equal_category"):
                    levels[level(count)] += 1
                    highest = max(highest, count)
                if tag == "R":
                    if not 2 <= count <= 16:
                        raise ValueError("recoding with unsupported cardinality")
                    recoded[kind] += 1
                    if kind not in ("graph_category", "equal_category"):
                        added[level(count)] += 1
                    if col in positions:
                        twice[f"{operation}_from_{kind}"] += 1
            if "C" in mask or "T" in coded:
                category_tables[level(highest)] += 1
    if (
        counts.total() != original["features"]
        or counts["equal_category"] != original["categorical_features"]
        or recoded.total() + counts["equal_category"] != changed["categorical_features"]
        or tables["original_typed"] != original["categorical_tables"]
        or tables["changed_typed"] != changed["categorical_tables"]
        or levels.total() != counts["graph_category"] + counts["equal_category"]
        or category_tables.total() != tables["original_generated_or_typed"]
        or added.total() != recoded["graph_numeric"] + recoded["equal_numeric"]
    ):
        raise ValueError("different feature counts from the paired training audit")
    return dict(
        training_order=audit["training_order"],
        inputs=sha(path.read_bytes()),
        original=counts,
        recoded=recoded,
        recoded_after_transform=twice,
        categories_by_observed_levels=levels,
        newly_recoded_numbers_by_levels=added,
        tables_by_largest_category=category_tables,
        tables=tables,
    )


def tally_windows(rows, masks, stats):
    """Count each physical table once. The four views change rows only."""
    names = (
        "tables",
        "features",
        "categorical_features",
        "categorical_tables",
        "binary",
        "multiclass",
        "regression",
    )
    if any(type(stats[k]) is not int or stats[k] < 0 or stats[k] % 4 for k in names):
        raise ValueError("coverage cannot be split into four equal passes")
    sizes = {k: stats[k] // 4 for k in names}
    tasks = {k: sizes[k] for k in ("binary", "multiclass", "regression")}
    if (
        sizes["tables"] != len(rows)
        or len({r["identity"] for r in rows}) != len(rows)
        or sum(tasks.values()) != len(rows)
        or sum(r["active"] for r in rows) != sizes["features"]
    ):
        raise ValueError("unexpected physical training population")
    equal = [r["active"] for r in rows if r["arm"] == "equal-weight"]
    num = sizes["categorical_features"]
    tables = sizes["categorical_tables"]
    if tables > len(equal) or num < tables or num > sum(sorted(equal, reverse=True)[:tables]):
        raise ValueError("impossible typed category totals")
    counts = Counter(equal_category=num, equal_numeric=sum(equal) - num)
    graph_tables = 0
    unknown = 0
    for row in rows:
        if row["arm"] == "equal-weight":
            continue
        mask = masks[row["identity"]]
        if row["arm"] not in origin.ARMS or len(mask) != row["active"] or set(mask) - set("CN?"):
            raise ValueError("unmatched graph inputs")
        counts.update(KEYS[c] for c in mask)
        graph_tables += int("C" in mask)
        unknown += int("?" in mask)
    return dict(
        tasks=tasks,
        original=counts,
        tables=dict(original_typed=tables, original_generated_or_typed=tables + graph_tables),
        tables_with_unresolved_columns=unknown,
    )


def windows(root, letter, masks, condition):
    target = f"v2-{condition}-{letter}"
    tag = "paper-" + target
    first = root.parent / tag
    if (first / "interrupted").is_dir():
        first /= "interrupted"
    plan = read(first / "schedule.json")
    spec = modal_reference.spec(target)
    checked = read(root / f"{tag}-windows.json")
    expected = read(DOC / f"mixture-plans-{letter}.json")["schedules"][condition]
    unique = training_windows.sources(plan["training"], spec)
    if (
        expected["schedule"] != schedules.digest(plan)
        or checked["schedule_sha256"] != expected["schedule"]
        or checked["training_order"] != tabicl_train.training_order(plan["training"])
        or checked["seed"] != SEEDS[letter]
        or Counter(r["arm"] for r in unique) != DRAWS[condition]
        or len({r["source_sha256"] for r in unique}) != 10000
    ):
        raise ValueError("different long training schedule")
    result = tally_windows(unique, masks, checked["coverage"])
    if expected["tasks"] != result["tasks"] or expected["columns"] != sum(
        result["original"].values()
    ):
        raise ValueError("changed task mix or feature counts")
    return dict(schedule_sha256=expected["schedule"], **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", choices=SEEDS)
    parser.add_argument("--parts", type=int, default=4)
    parser.add_argument("--conditions", choices=DRAWS, nargs="+", default=["10000"])
    args = parser.parse_args()
    if args.cache:
        cache(args.root, args.pool, args.cache, args.out)
    else:
        masks, altered, evidence = source_masks(args.root, args.pool, args.parts)
        runs = {letter: summarize(args.root, letter, masks, altered) for letter in SEEDS}
        longer = {
            condition: {letter: windows(args.root, letter, masks, condition) for letter in SEEDS}
            for condition in args.conditions
        }
        save(
            args.out, dict(diagnostic_only=True, evidence=evidence, exposures=runs, windows=longer)
        )
