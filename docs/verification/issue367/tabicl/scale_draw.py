"""Preserve original task positions when substituting new synthetic sources."""

from collections import Counter, defaultdict

import matched_design as design
import matched_freeze as freeze
import scale_candidates as cat
from mixture367 import typed_schedule as schedule

VERSION = design.blend.VERSIONS["search"]


def cell(item):
    name = "common" if item.origin in design.blend.COMMON else item.origin
    rare = item.imbalanced if (name, item.k) == ("common", 2) else None
    return name, item.k, rare


def quotas():
    counts = Counter({(name, k, None): n for (name, k), n in cat.QUOTAS.items()})
    total = counts.pop(("common", 2, None))
    counts["common", 2, True] = 1680
    counts["common", 2, False] = total - 1680
    return counts


def select(groups):
    """Use exactly the membership rule in design.searched, before any slot assignment."""
    _, _, broad, hard, percent = cat.POLICY
    selected = []
    for (name, k), count in cat.QUOTAS.items():
        choices = [s.choose(percent) for s in groups[name, k]]
        if name == "common":
            selected.extend(design.take_common(choices, count, 1680, broad, hard))
        else:
            selected.extend(design.take(choices, count, broad, hard))
    if Counter(map(cell, selected)) != quotas():
        raise ValueError("unmatched replacement quotas")
    return selected


def check_slot(target, member):
    if cell(target) != cell(member) or target.obs["effective"] != member.obs["effective"]:
        raise ValueError("different source cell or task at slot")


def same_choice(here, expected):
    """The context key of a mask and its base is intentionally identical."""

    def proof(r):
        return (
            r.key,
            r.arm,
            r.original,
            r.kept,
            *(r.obs[k] for k in schedule.KEYS),
            freeze.digest(r.corruption),
        )

    if Counter(map(proof, here)) != Counter(map(proof, expected)):
        raise ValueError("different selected membership or masking")


def assign(targets, members):
    if not targets or len(targets) != len(members):
        raise ValueError("assignment requires equal nonzero group sizes")
    occupied = {i.key for i in members}
    if len(occupied) != len(members) or len({i.key for i in targets}) != len(targets):
        raise ValueError("duplicate member of a matching group")
    for item in [*targets, *members]:
        check_slot(targets[0], item)
    # Candidate priority adds a constant to the total cost of a square assignment.
    aligned = design.match(targets, sorted(members, key=lambda r: r.key))
    same_choice(aligned, members)
    return aligned


def allocate(first, members):
    """Pair only within each of the 51 cells. Preserve the order of the old slots."""
    prior = defaultdict(list)
    current = defaultdict(list)
    for former, new in zip(first, members, strict=True):
        prior[cell(former)].append(former)
        current[cell(new)].append(new)
    if any(Counter(map(cell, rows)) != quotas() for rows in (first, members)):
        raise ValueError("different family quotas")
    pairs = {}
    for key in quotas():
        ordered = assign(prior[key], current[key])
        pairs.update((i.key, j) for i, j in zip(prior[key], ordered, strict=True))
    if len(pairs) != 10000:
        raise ValueError("unmatched positions")
    return [pairs[i.key] for i in first]


def build_index(members):
    return [
        i.index(s, "search", VERSION) for s, i in zip(schedule.addresses(), members, strict=True)
    ]


def verify(old, members, protected):
    original = build_index(old.first)
    if freeze.digest(original) != cat.stock.SELECTED:
        raise ValueError("unmatched original assignments")
    seen = set(old.reserve).union(protected)
    design.blend.check(original, VERSION, seen)
    for former, new in zip(old.first, members, strict=True):
        check_slot(former, new)
        if any(new.obs[k] in seen for k in schedule.KEYS):
            raise ValueError("overlap with original, validation or protected examples")
    if (
        len({item.obs["source_sha256"] for item in members}) != 10000
        or len({item.key for item in members}) != 10000
    ):
        raise ValueError("duplicate physical or labeled source")
    if Counter(map(cell, members)) != quotas():
        raise ValueError("wrong distribution")
    updated = build_index(members)
    design.blend.check(updated, VERSION, seen)
    seals = {}
    for seed in (36701, 36702):
        a, b = [
            freeze.order(index, freeze.digest(index), VERSION, seed, old.reserve)
            for index in (original, updated)
        ]
        if a != b:
            raise ValueError("changed slot, class, window or task order")
        seals[str(seed)] = a
    return updated, seals
