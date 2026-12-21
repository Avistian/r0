"""Fill two passes of #367 slots with new, disjoint sources for the #35 continuation."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import extension_regression as regression
import matched_coverage as coverage
import matched_design as design
import matched_freeze as freeze
import scale_candidates as cat
import scale_draw as study
import scale_freeze
import scale_measure as measure
from architecture35 import frozen
from mixture367 import typed_schedule as schedule

PARTS = 11
SOURCES = 5014


def measured(folder, part):
    """Check all attempted requests and bind measurements to accepted bytes in order."""
    base = folder / f"binary-{part}"
    source = base / "selection.jsonl"
    inputs = frozen.sha(source)
    header, rows = measure.intake(base, inputs)
    if header["pilot"] or header["part"] != part or header["parts"] != PARTS:
        raise ValueError("unapproved supplement schedule")
    file = folder / f"binary-{part}.jsonl"
    meta, *body = map(json.loads, file.read_bytes().splitlines())
    if meta != dict(
        kind="binary",
        source=inputs,
        code=measure.code(),
        size=len(rows),
        part=part,
        parts=PARTS,
        pilot=False,
    ):
        raise ValueError("unmatched measurement code or incomplete supplement")
    additions = []
    for row, item in zip(rows, body, strict=True):
        request = row["request"]
        candidate = cat.restore(item["arm"], item)
        example = candidate.base
        if (
            item["address"] != request["slot"]
            or example.k != 2
            or example.obs["minority"] != row["minority"]
            or row["minority"] < 32
            or example.imbalanced != request["rare"]
            or example.arm != ("rare" if example.imbalanced else "supplement")
            or any(example.obs[k] != row[k] for k in schedule.KEYS)
        ):
            raise ValueError("wrong binary stratum or payload")
        additions.append(candidate)
    attempts = Counter(json.loads(line)["reason"] for line in source.read_bytes().splitlines()[1:])
    return additions, dict(source=inputs, measured=frozen.sha(file), counts=attempts)


def select(pool):
    """Same priority, within-cell mask and quotas. Odd cells need one two-view source."""
    groups = design.split_sources(pool)
    result = {}
    _, _, broad, hard, percent = cat.POLICY
    for cell, total in study.quotas().items():
        name, classes, _ = cell
        options = [s.choose(percent) for s in groups[name, classes]]
        eligible = [r for r in options if study.cell(r) == cell]
        result[cell] = design.take(eligible, (total + 1) // 2, broad, hard)
    chosen = [i for batch in result.values() for i in batch]
    if len(chosen) != SOURCES or len({i.key for i in chosen}) != SOURCES:
        raise ValueError("wrong number of unique labeled contexts")
    measure.unique([i.obs for i in chosen])
    return result, chosen


def conflicts(orders, sources):
    """A pair of original slots sharing an update must use different new sources."""
    adjacent = defaultdict(set)
    for order in orders.values():
        for i in range(0, 20000, frozen.BATCH):
            slots = {sources[j // 4]["slot"] for j in order[i : i + frozen.BATCH]}
            if len(slots) != frozen.BATCH:
                raise ValueError("duplicate training slot within an update")
            for slot in slots:
                adjacent[slot].update(slots)
    return adjacent


def assign(targets, members, adjacent):
    """Match original positions by labeled context, with disjoint windows per source."""
    if len(members) != (len(targets) + 1) // 2:
        raise ValueError("incorrect cell size")
    # Two equal assignments except that the final member in odd cells appears once.
    allocated = {}
    first_slot = {}
    split = len(members)
    for side, pairs in enumerate((targets[:split], targets[split:])):
        half = [item for _, item in pairs]
        if not half:
            continue
        choices = sorted(members[: len(half)], key=lambda r: r.key)
        costs = design.cdist(design.coordinates(half), design.coordinates(choices), "cityblock")
        if side:
            index = {first_slot[m.key]: j for j, m in enumerate(choices)}
            for i, (slot, _) in enumerate(pairs):
                for neighbor in adjacent[slot]:
                    if neighbor in index:
                        costs[i, index[neighbor]] = float("inf")
        rows, cols = design.linear_sum_assignment(costs)
        for i, j in zip(rows, cols, strict=True):
            slot, target = pairs[i]
            replacement = choices[j]
            study.check_slot(target, replacement)
            if not side:
                first_slot[replacement.key] = slot
            allocated[slot] = (replacement, 2 * side)
    return allocated


def bind(old, choices, sources, orders):
    original = study.build_index(old.first)
    if freeze.digest(original) != frozen.INDEX:
        raise ValueError("different source bank")
    grouped = defaultdict(list)
    for row, item in zip(original, old.first, strict=True):
        grouped[study.cell(item)].append((row["slot"], item))
    mapping = {}
    adjacent = conflicts(orders, sources)
    for cell, rows in grouped.items():
        mapping.update(assign(rows, choices[cell], adjacent))
    return slots(mapping, sources)


def slots(mapping, sources):
    expanded, records = [], []
    for prior in sources:
        slot = prior["slot"]
        member, offset = mapping[slot]
        if (
            member.k != schedule.class_count(slot)
            or member.obs["effective"] != prior["task_type"]
            or (member.k and prior["class_order"] != schedule.class_order(slot))
        ):
            raise ValueError("different class count, task or class mapping")
        record = dict(prior, **{k: member.obs[k] for k in schedule.KEYS})
        expanded.append(member)
        records.append(dict(record, offset=offset))
    if Counter(map(study.cell, expanded)) != study.quotas():
        raise ValueError("different allocation")
    return records, expanded


def plan(records, orders):
    """Replay the first two passes by slot in each seed. Emit a common random-access cache."""
    traces = {}
    digests = {}
    for seed, order in orders.items():
        positions = []
        visits = set()
        trace = []
        for i, j in enumerate(order[:20000]):
            index, window = divmod(j, 4)
            if window != i // 10000:
                raise ValueError("different parent pass")
            row = records[index]
            used = row["offset"] + window
            if used not in range(4) or (row["source_sha256"], used) in visits:
                raise ValueError("repeated or invalid source window")
            visits.add((row["source_sha256"], used))
            positions.append(2 * index + window)
            trace.append(dict(row, window=used))
        if sorted(positions) != list(range(20000)):
            raise ValueError("different view coverage")
        if any(
            len({v["source_sha256"] for v in trace[i : i + 4]}) != 4 for i in range(0, 20000, 4)
        ):
            raise ValueError("related views share an update")
        traces[seed] = positions
        digests[seed] = freeze.digest(trace)
    if set(traces) != set(frozen.SCHEDULES):
        raise ValueError("missing seed")
    return traces, digests


def controls(root, old):
    """Rebuild only missing original catalog entries from the verified typed archive."""
    typed = root / "typed-10000/index.json"
    rows = cat.stock.read(typed, cat.TYPED)
    known = {s.base.original for s in old.sources if s.base.arm == "fresh"}
    with TemporaryDirectory() as work, ZipFile(root / "typed-10000.zip") as archive:
        folder = Path(work) / "typed-10000"
        (folder / "ready").mkdir(parents=True)
        (folder / "index.json").write_bytes(typed.read_bytes())
        for row in rows:
            if row["identity"] not in known:
                name = "ready/" + row["identity"] + ".npz"
                raw = archive.read(name)
                if cat.stock.sha(raw) != row["sha256"]:
                    raise ValueError("unapproved typed reference payload")
                (folder / name).write_bytes(raw)
        return scale_freeze.controls(Path(work), old)


def allocate(old, candidates, protected, peers, sources, orders, panels):
    """Prefer a complete replacement. Only documented capacity or quality failures allow less."""
    available = Counter(study.cell(s.choose(cat.POLICY[-1])) for s in candidates)
    short = study.quotas() - available
    result = dict(shortfall=[[*cell, n] for cell, n in short.items()])
    if not short:
        groups = design.split_sources(candidates)
        chosen = study.select(groups)
        _, independent = design.searched(groups, *cat.POLICY)
        study.same_choice(chosen, independent)
        members = study.allocate(old.first, chosen)
        index, seals = study.verify(old, members, protected)
        result.update(index=freeze.digest(index), orders=seals)
        mapping = {row["slot"]: (item, 0) for row, item in zip(index, members, strict=True)}
        records, expanded = slots(mapping, sources)
        result["profile"] = coverage.profile(expanded)
        overlap = freeze.replaced({s.key for s in members}, peers)
        values = coverage.expected({"unique": chosen}, panels)["unique"]
        result["violations"] = coverage.compare(result["profile"], values, overlap)["violations"]
        if not result["violations"]:
            return chosen, records, expanded, result, values
    choices, selected = select(candidates)
    records, expanded = bind(old, choices, sources, orders)
    values = coverage.expected({"unique": selected}, panels)["unique"]
    return selected, records, expanded, result, values


def draw(root, folder, historical, pool, base):

    old = cat.legacy(root)
    panels, protected = scale_freeze.panels(historical)
    peers = controls(root, old)
    batches, locations, reg = regression.regressions(old, base)
    added, receipts = zip(*(measured(folder, i) for i in range(PARTS)), strict=True)
    counts = sum((r["counts"] for r in receipts), Counter())
    if counts["accepted"] != sum(map(len, added)):
        raise ValueError("inconsistent attempts")
    candidates = cat.append(old, [*added, *batches.values()], protected)
    sources, orders = frozen.schedules(pool)
    selected, records, expanded, full, values = allocate(
        old, candidates, protected, peers, sources, orders, panels
    )
    traces, schedules = plan(records, orders)
    # Profile 10k weighted slots. Count discovery coverage on distinct problems only.
    profile = coverage.profile(expanded)
    print("counts", profile["counts"], flush=True)
    physical = {r.obs["source_sha256"] for r in selected}
    parents = {r.obs["source_sha256"] for r in old.first}
    if not physical.isdisjoint(parents):
        raise ValueError("reused parent problem")
    changes = {k: len({s.key for s in selected} - control) for k, control in peers.items()}
    report = coverage.compare(profile, values, dict(changes, parent=len(physical)))
    per_cell = Counter(map(study.cell, selected))
    summary = dict(
        policy=cat.POLICY,
        original=frozen.INDEX,
        selected=len(physical),
        full_draw=full,
        regression=reg,
        slots=len(records),
        protected=len(protected),
        replacements=report,
        attempts=counts,
        receipts=receipts,
        original_profile=coverage.profile(old.first),
        index=freeze.digest(records),
        schedules=schedules,
        cells=[[*cell, n, per_cell[cell]] for cell, n in study.quotas().items()],
    )
    print("violations", report["violations"], flush=True)
    if report["violations"]:
        raise ValueError("failed mixture qualification")
    return selected, records, traces, summary, locations
