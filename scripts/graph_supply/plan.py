"""An addressed width-512 stress schedule. Refusals never change an accepted slot's role."""

import time
from dataclasses import asdict, dataclass, replace
from functools import lru_cache, partial

import numpy as np

from . import equal, graph, routing, source, strata, support_screen
from .demand import ROWS, context_size


@dataclass(frozen=True)
class Job:
    slot: int
    group: str
    classes: int
    rows: int
    address: int


@dataclass(frozen=True)
class Binary(Job):
    balance: str


@dataclass(frozen=True)
class Match(Binary):
    eligible: str


@dataclass(frozen=True)
class Sibling(Match):
    origin: int
    part: int


def _balance(job, y, stats):
    eligible = job.eligible if isinstance(job, Match) else job.balance
    n = min(context_size(job.rows), graph.SLAB)
    count = strata.check(y, eligible, context=n)
    stats["min_class"] = count
    if isinstance(job, Match):
        stats["selected"] = "rare" if count <= strata.bounds(n)[1] else "other"


@lru_cache(maxsize=32)
def _block(block, tall):
    # Round the #426 source counts to 200 accepted tables. Preserve the high
    # binary share of typed graphs. This is a fixed-width throughput workload,
    # separate from the offline ranking and quality audit of a training bank.
    work = []
    counts = (
        (("typed", 75, 6), ("native", 42, 20), ("history", 42, 20), ("nine-wide", 41, 19))
        if tall
        else (
            ("typed", 70, 6),
            ("native", 39, 18),
            ("history", 39, 18),
            ("nine-wide", 39, 19),
            ("equal", 13, 6),
        )
    )
    for group, n, reg in counts:
        work.extend([(group, 0)] * reg)
        if group == "typed":
            binary = 63 if tall else 59
            work.extend([(group, 2)] * binary)
            work.extend((group, 3 + (j + block * 5) % 8) for j in range(n - reg - binary))
        else:
            work.extend((group, 2 + (j + block * (n - reg)) % 9) for j in range(n - reg))
    np.random.default_rng([36785, block, int(tall)]).shuffle(work)
    return tuple(work)


def balanced_role(first, slot):
    """Match the 1,680 / 2,950 minority share among the 63 typed binary slots per block.

    Use a cumulative integer quota to avoid a rounding bias across boundaries.
    The graph-only block already fixes the type, class count and slot order.
    """
    block, position = divmod(slot, 200)
    entries = _block(block, True)
    group, classes = entries[position]
    if (group, classes) != ("typed", 2):
        return group, classes, None
    rank = (first // 200 + block) * 63 + entries[:position].count(("typed", 2))
    remainder = (rank * 1680 + 1475) % 2950
    return group, classes, "rare" if remainder + 1680 >= 2950 else "other"


class Plan:
    def __init__(self, rows, *, offset, stratified=False):
        if type(stratified) is not bool or stratified and rows != 4096:
            raise ValueError("the 51-cell mix requires 4096 rows")
        self.stratified = stratified
        if (
            rows not in ROWS
            or type(rows) is not int
            or type(offset) is not int
            or not 0 <= offset < 1_000_000_000
        ):
            raise ValueError("invalid delivery plan")
        self.rows = rows
        self.graph = offset
        self.equal = offset

    def role(self, slot):
        if self.stratified:
            return strata.role(slot)
        block, index = divmod(slot, 200)
        group, classes = _block(block, self.rows > graph.SLAB)[index]
        return group, classes, None

    def key(self, group, classes, balance=None):
        if self.stratified:
            return group, classes, balance
        return group, bool(classes)

    def issue(self, slot):
        if type(slot) is not int or slot < 0:
            raise ValueError("invalid slot")
        group, classes, balance = self.role(slot)
        if group == "equal":
            address = self.equal
            self.equal += 1
        else:
            address = 1_000_000_000 + self.graph
            self.graph += 1
        if balance:
            return Binary(slot, group, classes, self.rows, address, balance)
        return Job(slot, group, classes, self.rows, address)


def levels(job, *, width=512):
    if type(width) is not int or not 1 <= width <= 512:
        raise ValueError("invalid input width")
    if job.group == "typed":
        rng = np.random.default_rng([36741, job.address])
        fraction = job.address % 4
        codes = [int(k) for k in rng.integers(2, 10, fraction * width // 4)]
        if fraction >= 2 and codes:
            codes[0] = int(rng.integers(10, 33))
        if fraction == 3 and len(codes) > 1:
            codes[1] = int(rng.choice((64, 128, 192, 320)))
        codes.extend([0] * (width - len(codes)))
        rng.shuffle(codes)
        return tuple(codes)
    from tabicl.prior.graph_lib._base import Context
    from tabicl.prior.graph_lib._config import PriorConfig
    from tabicl.prior.graph_lib._properties import sample_categorical_sizes

    # Separate the schema stream from the node and observation stream.
    with graph.seeded(job.address ^ 0x80000000):
        ctx = Context(config=PriorConfig(), device="cpu")
        return tuple(map(int, sample_categorical_sizes(width, ctx, max_cat_size=200)))


def _assess(job, stats, x, y, levels):
    if len(y) != context_size(job.rows) or stats.get("oob") != "accepted":
        raise ValueError("unexpected proposal for support screen")
    start = time.monotonic()
    result = support_screen.decide(
        x, y, levels, classes=job.classes, slot=job.slot, address=job.address
    )
    stats.update(result, raw_status="accepted")
    if job.classes in (0, 2):
        stats["shortcut_s"] = time.monotonic() - start
        if result["screen"] != "retained":
            raise graph.Refused("screen_" + result["screen"])


def _make(job, stats, sample, width, observe, assess):
    n = context_size(job.rows)
    if job.group == "equal":
        if not 64 <= job.rows <= 4096:
            raise ValueError("Equal-weight is restricted to Stage A")
        q = equal.proposal(job.address, classes=job.classes, rows=job.rows, width=width)
        stats["family"] = q.family
        if assess is not None:
            return equal.admit(q, stats, assess=assess)
        return equal.admit(q, stats)
    else:
        seed = job.origin if isinstance(job, Sibling) else job.address
        codes = levels(replace(job, address=seed), width=width)
        stats["family"] = "graph_scm"
        routed = job.group in ("history", "nine-wide")
        if not routed and job.group not in ("typed", "native"):
            raise ValueError("unrecognized graph slot")
        request = graph.Request(
            seed,
            job.rows,
            codes,
            job.classes,
            independent=job.group == "typed" or job.rows > graph.SLAB,
        )

        def check(x, y):
            if isinstance(job, Binary):
                _balance(job, y, stats)
            source.screen(x, y, codes, job.classes, n, route=False, stats=stats)

        def inspect(y):
            try:
                source.check_target(y, job.classes, n)
                if isinstance(job, Binary):
                    _balance(job, y, stats)
            except graph.Refused:
                stats["early_target"] = True
                raise

        # A routed task's target is decided by its response function. Testing
        # the unmodified label here would select on the wrong response.
        table = sample(
            request,
            screen=None if routed else check,
            inspect_target=None if routed else inspect,
            stats=stats,
        )
        x, y = table.x, table.y
        stats.update(nodes=table.nodes, disjoint=table.disjoint_graphs)
        if routed:
            x, y = routing.render(job, x, y, stats)
            codes = routing.levels(codes, stats)
            check(x, y)
    if x.shape != (job.rows, width):
        raise ValueError("producer shape mismatch")
    if observe and job.group != "equal":
        from . import observation

        x = observation.present(job, x, y, codes, n, stats)
    stats["categories"] = sum(k > 0 for k in codes)
    start = time.monotonic()
    example = source.prepare(x, y, codes, job.classes, n)
    stats["pack_s"] = time.monotonic() - start
    if assess is not None:
        assess(x[:n], y[:n], codes)
    return example


def produce(job, *, sample=None, width=512, observe=False, screened=False):
    if type(screened) is not bool or screened and not 128 <= job.rows <= 4096:
        raise ValueError("outside support screen envelope")
    if observe and (job.rows > 4096 or width < 2):
        raise ValueError("outside observation envelope")
    if sample is None and isinstance(job, Sibling):
        raise ValueError("continuation requires the original worker")
    start = time.monotonic()
    cpu = time.process_time()
    stats = dict(asdict(job), width=width)
    if screened:
        stats.update(
            quality_version=support_screen.VERSION, raw_status="refused", screen="not_scored"
        )
    assess = partial(_assess, job, stats) if screened else None
    try:
        example = _make(
            job, stats, graph.draw if sample is None else sample, width, observe, assess
        )
        stats["status"] = "accepted"
    except graph.Refused as exc:
        stats.update(status="refused", reason=str(exc)[:500])
        example = None
    stats.update(wall=time.monotonic() - start, cpu=time.process_time() - cpu)
    return example, stats
