"""Reproduce the corrected draw before admitting disjoint, fully measured supplements."""

import json
from collections import Counter
from dataclasses import dataclass

import context_draw as draw
import context_grid as grid
import matched_design as design
import matched_supply as supply
import scale_measure as measure
import scale_stock as stock
from mixture367 import typed_schedule as schedule

TYPED = "30be5f66cda164ea59a89e94424989496c153d3ccfc8977e4e845d4dfd38f130"
POLICY = (3500, "native", True, False, 6)
FAMILIES = measure.reg.NEW
QUOTAS = design.blend.grid_counts(*POLICY[:2])


@dataclass
class Original:
    sources: list
    first: list
    selected: list
    reserve: set
    used: set


def identifiers(item):
    """Include both file variants and the context key as well as the raw source."""
    keys = {item.base.key, item.base.original}
    for option in (item.base, item.changed):
        if option is not None:
            keys.update(option.obs[k] for k in schedule.KEYS)
    return keys


def restore(arm, record, slot=None, provenance=None):
    base = record["base"]
    raw, kept = base["identity"], tuple(record.get("kept", ()))
    if provenance is not None:
        raw, kept, identity, value = provenance.pop(base["source_sha256"])
        if identity != base["identity"] or value != base["sha256"]:
            raise ValueError("unmatched source table")
    original = supply.Option(arm, slot, raw, base, base["quality"], None, kept)
    candidate = draw.restore(original, record)
    if not all(measure.reg.a.hash_id(k) for k in identifiers(candidate)):
        raise ValueError("invalid candidate digest")
    return candidate


def frozen(root):
    """Use the archived published receipts directly, independent of later code changes."""
    proof = stock.read(stock.ROOT / "context-replay.json", stock.PROOF)
    return stock.read(root / "frozen/sealed.json", proof["original_seal"])


def origins(root, arm, ref):
    folder = root / "bank" / arm
    plan = stock.read(folder / "receipt.json", ref["bank"])
    raw = measure.reg.a.checked(folder / "items.jsonl", plan["records"])
    lines = raw.splitlines()[1:]
    if len(lines) != ref["positions"] or plan["arm"] != arm:
        raise ValueError("unmatched legacy inventory")
    records = list(map(json.loads, lines))
    if "trim" in ref:
        folder = root / "trim" / arm
        info = stock.read(folder / "receipt.json", ref["trim"]["sha256"])
        corrected = list(map(json.loads, (folder / "items.jsonl").read_bytes().splitlines()))
        key = stock.sha(json.dumps(corrected, sort_keys=True, allow_nan=False).encode())
        if key != info["records"] or info["input_sha256"] != ref["bank"]:
            raise ValueError("unmatched legacy trimming receipt")
        expected = [i for i, r in enumerate(records) if r.get("rejected") == "constant"]
        for i, row in zip(expected, corrected, strict=True):
            if any(row[k] != records[i][k] for k in ("key", "raw", "original")):
                raise ValueError("different source before constant removal")
            records[i] = row
    output = {}
    for row in records:
        if "base" not in row:
            continue
        base = row["base"]
        if row["key"] != base["source_sha256"] or row["key"] in output:
            raise ValueError("unmatched legacy source")
        output[row["key"]] = (
            row["original"],
            tuple(row.get("trim", ())),
            base["identity"],
            base["sha256"],
        )
    if len(output) != ref["eligible"]:
        raise ValueError("missing legacy provenance")
    return output


def legacy(root):
    proof = stock.read(stock.ROOT / "context-replay.json", stock.PROOF)
    index = stock.read(root / "repeat/selected/search-repeat/index.json", stock.SELECTED)
    typed = root / "typed-10000"
    held = schedule.monitors(json.loads((typed / "monitors.json").read_bytes()))
    reserved = {r[k] for records in held.values() for r in records for k in schedule.KEYS}
    table = stock.read(typed / "index.json", TYPED)
    slots = {r["source_sha256"]: r["slot"] for r in table}
    items = []
    used = set(reserved)
    receipts = frozen(root)["inputs"]["inputs"]
    for arm, source in proof["inputs"].items():
        provenance = origins(root, arm, receipts[arm])
        raw = measure.reg.a.checked(
            root / "context-redraw-v2" / arm / "rows.jsonl", source["rows_sha256"]
        )
        head, *rows = raw.splitlines()
        info = json.loads(head)
        if (
            info["arm"] != arm
            or info["seal"] != proof["original_seal"]
            or len(rows) != source["count"]
            or info["size"] != len(rows)
        ):
            raise ValueError("different observation population")
        start = len(items)
        for line in rows:
            rec = json.loads(line)
            slot = slots[rec["base"]["source_sha256"]] if arm == "fresh" else None
            source_row = restore(arm, rec, slot, provenance)
            ids = identifiers(source_row)
            if ids & reserved:
                raise ValueError("overlap with reserved synthetic examples")
            used.update(ids)
            items.append(source_row)
        if (
            provenance
            or sum(s.changed is not None for s in items[start:]) != source["masked_alternatives"]
        ):
            raise ValueError("different mask eligibility")
    sources = grid.assign(items)
    if (
        len(sources) != proof["physical_sources"]
        or Counter(s.base.arm for s in sources) != proof["ownership"]
    ):
        raise ValueError("changed physical ownership")
    reproduced, first = design.searched(design.split_sources(sources), *POLICY)
    if reproduced != index:
        raise ValueError("failed to reproduce the original choice")
    by_key = {s.base.key: s for s in sources}
    selected = [by_key[item.key] for item in first]
    return Original(sources, first, selected, reserved, used)


def leftover(old):
    members = {s.obs["source_sha256"] for s in old.first}
    available = [s for s in old.sources if s.base.obs["source_sha256"] not in members]
    if len(members) != 10000 or len(available) != 19833:
        raise ValueError("unexpected remaining supply")
    return available


def append(old, extras, protected=()):
    if (old.used - old.reserve).intersection(protected):
        raise ValueError("overlap between original inventory and protected sources")
    seen = old.used.union(protected)
    collection = leftover(old)
    for addition in extras:
        for source in addition:
            ids = identifiers(source)
            if seen & ids:
                raise ValueError(
                    "overlap with the original inventory, monitors or another supplement"
                )
            seen.update(ids)
            collection.append(source)
    return sorted(collection, key=lambda s: s.base.key)


def regression_origins(name, proof, digest, measurements):
    """Join original episode IDs to transformed tables in the verified replay order."""
    header, *rows = map(json.loads, measure.reg.a.checked(proof, digest).splitlines())
    family = name if name == "surplus" else name.rsplit("-", 1)[0]
    if (
        header["arm"] != family
        or header["pilot"] is not None
        or header["hash_seed"] != 0
        or header["pins"] != measure.reg.EXPECTED
        or header["programs"] != measure.reg.code()
        or len(rows) != len(measurements)
        or len(rows) != header["rows"]
    ):
        raise ValueError("different regression origins")
    measure.unique(rows)
    retained = {}
    for row, item in zip(rows, measurements, strict=True):
        key = row["source_sha256"]
        if (
            key != item["source"]
            or row["address"] != item["address"]
            or row["arm"] != item["arm"]
            or row["task_type"] != "regression"
            or (name != "surplus" and name != f"{row['arm']}-{row['block']}")
            or len(row["mask"]) != row["active"]
            or set(row["mask"]) - {"C", "N"}
        ):
            raise ValueError("different regression origin")
        if "base" in item:
            base = item["base"]
            if base["source_sha256"] != key or base["identity"] == row["identity"]:
                raise ValueError("unmatched transformed regression identity")
            retained[key] = (row["identity"], tuple(item["kept"]), base["identity"], base["sha256"])
    return retained


def addition(name, path, digest, *, source, proof=None):
    """Inspect one complete measurement file whose digest has been fixed beforehand."""
    raw = measure.reg.a.checked(path, digest)
    if not raw.endswith(b"\n"):
        raise ValueError("incomplete file")
    header, *body = map(json.loads, raw.splitlines())
    if (
        header["pilot"] is not False
        or len(body) != header["size"]
        or not body
        or header["code"] != measure.code()
        or not measure.reg.a.hash_id(header["source"])
        or header["source"] != source
    ):
        raise ValueError("unapproved measurement receipt")
    binary = name.startswith("binary-")
    provenance = None
    if binary:
        part = header["part"]
        if (
            header["kind"] != "binary"
            or header["parts"] != 3
            or type(part) is not int
            or part not in range(3)
            or name != f"binary-{part}"
        ):
            raise ValueError("unexpected binary partition")
        requests = measure.gen.requests()[part::3]
        permitted = {measure.gen.policy.request(i, 0).slot: i for i in requests}
        if len(permitted) != len(requests):
            raise ValueError("repeated planned slot")
    else:
        if header["kind"] != "regression" or proof is None:
            raise ValueError("expected regression inventory")
        provenance = regression_origins(name, proof, source, body)
        if name == "surplus":
            if Counter(r["arm"] for r in body) != {"native": 761, "history": 10}:
                raise ValueError("different surplus")
        else:
            arm, number = name.rsplit("-", 1)
            if (
                arm not in FAMILIES
                or int(number) not in FAMILIES[arm]
                or name != f"{arm}-{int(number)}"
            ):
                raise ValueError("unknown inventory")
            plan = measure.reg.p.plan(arm, int(number))
            possible = {r["address"] for r in plan if r["task"] == "regression"}
            if any(r["arm"] != arm or r["address"] not in possible for r in body):
                raise ValueError("unplanned source")
            if arm != "native" and len(body) != {"history": 336, "nine-wide": 354}[arm]:
                raise ValueError("unmatched ranking quotas")
    if len({r["address"] for r in body}) != len(body):
        raise ValueError("duplicate candidate address")
    possibilities = []
    for rec in body:
        if not binary and rec.get("rejected"):
            if "base" in rec or "variant" in rec:
                raise ValueError("refused proposal retained")
            continue
        if "rejected" in rec or "base" not in rec:
            raise ValueError("unmatched candidate decision")
        option = restore(rec["arm"], rec, provenance=provenance)
        if binary:
            i = permitted.get(rec["address"])
            if i is None or option.base.k != 2:
                raise ValueError("unexpected binary request")
            rare = measure.gen.policy.request(i, 0).rare
            if (
                rare != option.base.imbalanced
                or option.base.arm != ("rare" if rare else "supplement")
                or option.base.obs["minority"] < 32
            ):
                raise ValueError("changed imbalance or source")
        elif option.base.k or rec["source"] != option.base.obs["source_sha256"]:
            raise ValueError("changed regression observation")
        possibilities.append(option)
    if provenance:
        raise ValueError("unconsumed regression origins")
    if not possibilities:
        raise ValueError("no eligible sources")
    return possibilities


def regression(pool, first):
    """Evaluate the predeclared stopping condition for each source independently."""
    groups = design.split_sources(pool)
    result = {}
    for arm in FAMILIES:
        quota = QUOTAS[arm, 0]
        rows = [s.choose(POLICY[-1]) for s in groups[arm, 0]]
        target = sum(s.quality["both_useful"] for s in first if not s.k and s.arm == arm)
        selected = design.take(rows, min(len(rows), quota), *POLICY[2:4])
        useful = sum(s.quality["both_useful"] for s in selected)
        low = sum(s.low_levels for s in selected)
        result[arm] = dict(
            available=len(rows),
            quota=quota,
            first_useful=target,
            useful=useful,
            two_levels=low,
            need_more=(len(rows) < quota or 100 * useful < 95 * target or low > 0),
        )
    return result


def verify_prefix(decisions):
    """The first qualifying prefix is binding. A family may run out of new blocks."""
    for name, blocks in FAMILIES.items():
        minimum = 2 if name == "history" else 1
        ordered = decisions[name]
        use = len(ordered)
        if (
            use < minimum
            or tuple(k for k, _ in ordered) != blocks[:use]
            or any(not more for _, more in ordered[minimum - 1 : -1])
            or (ordered[-1][1] and use < len(blocks))
        ):
            raise ValueError(f"unapproved regression prefix for {name}")


def inventory(old, batches, protected):
    required = {"binary-0", "binary-1", "binary-2", "surplus"}
    allowed = required | {f"{arm}-{i}" for arm, blocks in FAMILIES.items() for i in blocks}
    if not required <= batches.keys() <= allowed or any(not v for v in batches.values()):
        raise ValueError("need three binary partitions, surplus and only planned regression blocks")
    pool = append(old, batches.values(), protected)
    starting = leftover(old) + batches["surplus"]
    stats = {}
    decisions = {}
    for arm, blocks in FAMILIES.items():
        rows = starting.copy()
        decisions[arm] = []
        for block in blocks:
            name = f"{arm}-{block}"
            if name in batches:
                rows.extend(batches[name])
                current = regression(rows, old.first)[arm]
                stats[name] = current
                decisions[arm].append((block, current["need_more"]))
    verify_prefix(decisions)
    return pool, stats
