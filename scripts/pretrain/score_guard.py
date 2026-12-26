"""Bound runaway attention scores on the metered specialists without changing inference.

Based on per-head post-update QK-Clip (Moonshot AI, Kimi K2, §2.1).
Our statistic samples the absolute scores of at most 32 support tokens per
table. It is not a bound on every score or a replacement for gradient clipping.
"""

import math

import torch

from . import plan

VERSION = "support-qk-clip-v2"
LIMIT = 100.0
TOKENS = 32
HEADS = 8
FIRST = 7_570_000
REGRESSION_LIMIT = 500.0
REGRESSION_LAYERS = (0, 1, 2, 9)
COLUMN_FIRST = 11_210_000
COLUMN_LIMIT = 500.0
COLUMN_VERSION = "classifier-column-qk-v1"
COLUMNS = 3
COLUMN_GROUPS = 32
COLUMN_ROWS = 16
CENTER_FIRST = 12_330_000
CENTER_VERSION = "support-derivative-bf16-v1"


def center_required(packet):
    """Keep earlier packet replays byte-compatible with their original journals."""
    if not plan.metered(packet):
        return False
    return packet["first"] >= CENTER_FIRST or (
        packet["first"] == 12_290_000
        and packet.get("stage") == "A"
        and packet.get("job") == "pretrain-45-0014-a2"
        and packet.get("retry_of") == "pretrain-45-0014"
        and packet.get("attempt") == 2
    )


def columns_required(packet):
    return plan.metered(packet) and packet["first"] >= COLUMN_FIRST


def required(packet):
    return plan.metered(packet) and (
        packet["first"] > FIRST
        or (
            packet["first"] == FIRST
            and packet.get("job") == "pretrain-45-0009-a2"
            and packet.get("attempt") == 2
            and packet.get("retry_of") == "pretrain-45-0009"
        )
    )


def _above(maxima, size, limit):
    if (
        not isinstance(maxima, list)
        or len(maxima) != size
        or any(type(v) is not float or not 0 <= v < math.inf for v in maxima)
    ):
        raise ValueError("invalid attention maxima")
    return sum(v > limit for v in maxima)


def _count(maxima, classification):
    if classification:
        return _above(maxima, HEADS, LIMIT)
    return _above(maxima, HEADS * len(REGRESSION_LAYERS), REGRESSION_LIMIT)


def _verify_columns(data, batches):
    if (
        not isinstance(data, dict)
        or set(data) != {"version", "maximum", "visits", "clipped", "limit"}
        or data["version"] != COLUMN_VERSION
        or data["limit"] != COLUMN_LIMIT
        or type(data["visits"]) is not list
        or len(data["visits"]) != COLUMNS
        or any(type(v) is not int or v < batches for v in data["visits"])
        or type(data["clipped"]) is not int
        or data["clipped"] != _above(data["maximum"], HEADS * COLUMNS, COLUMN_LIMIT)
    ):
        raise ValueError("unverified column attention update")


def verify(row, recorded, batches, *, columns=None, centered=None):
    """Match the live receipt to the training journal and accumulation boundaries."""
    data = row.get("qk_guard")
    if not row["stepped"]:
        if "qk_guard" in row or recorded is not None:
            raise ValueError("unexpected attention update")
        return
    expected = {"version", "maximum", "batches", "clipped"}
    # A standalone history reader may span both policies. The paid audit
    # always supplies the expected policy from its immutable packet.
    if columns is None:
        columns = isinstance(data, dict) and "columns" in data
    if columns and row["classification"]:
        expected.add("columns")
    if centered is None:
        centered = isinstance(data, dict) and "precision" in data
    if centered and not row["classification"]:
        expected.add("precision")
    if (
        not isinstance(data, dict)
        or data != recorded
        or set(data) != expected
        or ("precision" in data and data["precision"] != CENTER_VERSION)
        or data["version"] != VERSION
        or type(data["batches"]) is not int
        or data["batches"] != batches
        or batches <= 0
        or type(data["clipped"]) is not int
        or data["clipped"] != _count(data["maximum"], row["classification"])
    ):
        raise ValueError("unverified attention update")
    if "columns" in data:
        _verify_columns(data["columns"], batches)


class HeadGuard:
    def __init__(self, block):
        if block.heads != HEADS or block.scale is None or block.rotary:
            raise ValueError("unexpected attention layout")
        self.block = block
        self.maximum = None
        self.batches = 0
        self.handle = block.register_forward_pre_hook(self.observe, with_kwargs=True)

    @torch.no_grad()
    def observe(self, block, args, kwargs):
        n = kwargs.get("context")
        if (
            block is not self.block
            or not block.training
            or len(args) != 1
            or args[0].ndim != 3
            or type(n) is not int
            or not 1 <= n < args[0].size(1)
        ):
            raise ValueError("unexpected attention support")
        # A separate FP32 projection keeps detached weights out of the training
        # autocast cache. No query row, target, or random number is consumed.
        stride = (n + TOKENS - 1) // TOKENS
        with torch.autocast(args[0].device.type, enabled=False):
            x = block.norm(args[0][:, :n:stride].float())
            q = block.scale(block.split(block.q(x)), n)
            k = block.split(block.k(x))
            scores = (q @ k.transpose(-2, -1)) * (1 / math.sqrt(q.size(-1)))
            peak = scores.abs().amax((0, 2, 3))
        self.maximum = peak if self.maximum is None else torch.maximum(self.maximum, peak)
        self.batches += 1

    def apply(self):
        return _apply((self,), classification=True)


class RegressionGuard:
    """Four blocks with rising scores. Leave all other blocks alone."""

    def __init__(self, blocks):
        if len(blocks) != 12:
            raise ValueError("unexpected attention depth")
        self.meters = tuple(HeadGuard(blocks[i]) for i in REGRESSION_LAYERS)

    def apply(self):
        return _apply(self.meters, classification=False)


class CenteredRegressionGuard(RegressionGuard):
    """Require one BF16 query projection in every centered block per microbatch."""

    def __init__(self, net):
        super().__init__(net.icl)
        net.use_centered_support()
        self.visits = [0] * len(net.icl)
        for i, block in enumerate(net.icl):
            block.scale.register_forward_hook(self.check(i, block))

    def check(self, i, block):
        def count(scale, args, query):
            # The QK meter also inspects the scale in FP32, under no_grad.
            if not torch.is_grad_enabled():
                return
            if not (block.training and block.center_support and query.dtype == torch.bfloat16):
                raise ValueError("unexpected regression attention precision")
            self.visits[i] += 1

        return count

    def apply(self):
        if any(n != self.meters[0].batches for n in self.visits):
            raise ValueError("incomplete regression attention precision observations")
        result = super().apply()
        self.visits = [0] * len(self.visits)
        return dict(result, precision=CENTER_VERSION)


class ColumnMeter:
    """Observe a bounded sample of support rows as they read the inducing states."""

    def __init__(self, column):
        self.column = column
        self.block = column.broadcast
        if self.block.heads != HEADS or self.block.rotary or self.block.scale is not None:
            raise ValueError("unexpected column attention layout")
        self.maximum = None
        self.visits = 0
        self.context = None
        column.register_forward_pre_hook(self.begin)
        self.block.register_forward_pre_hook(self.observe)

    def begin(self, column, args):
        if (
            column is not self.column
            or not column.training
            or len(args) != 2
            or args[0].ndim != 3
            or type(args[1]) is not int
            or not 1 <= args[1] < args[0].size(1)
        ):
            raise ValueError("invalid column attention support")
        # A non-reentrant checkpoint may stop before the broadcast on replay.
        # Keep only the length, never a reference to the cell grid.
        self.context = args[1]

    @torch.no_grad()
    def observe(self, block, args):
        n, self.context = self.context, None
        if (
            block is not self.block
            or not block.training
            or n is None
            or len(args) != 2
            or args[0].ndim != 3
            or args[1].ndim != 3
            or not 0 < args[0].size(0) == args[1].size(0)
            or not 1 <= n < args[0].size(1)
            or not 1 <= args[1].size(1) <= 128
        ):
            raise ValueError("unexpected column attention inputs")
        groups = math.ceil(args[0].size(0) / COLUMN_GROUPS)
        stride = math.ceil(n / COLUMN_ROWS)
        with torch.autocast(args[0].device.type, enabled=False):
            x = block.norm(args[0][::groups, :n:stride].float())
            source = block.norm(args[1][::groups].float())
            q = block.split(block.q(x))
            k = block.split(block.k(source))
            scores = (q @ k.transpose(-2, -1)) * (1 / math.sqrt(q.size(-1)))
            peak = scores.abs().amax((0, 2, 3))
        self.maximum = peak if self.maximum is None else torch.maximum(self.maximum, peak)
        self.visits += 1


class ClassifierGuard:
    """Preserve the ICL guard and independently control each broadcast head."""

    def __init__(self, net):
        if len(net.column) != COLUMNS:
            raise ValueError("unexpected column attention depth")
        self.icl = HeadGuard(net.icl[0])
        self.meters = tuple(ColumnMeter(block) for block in net.column)
        self.updates = 0

    @torch.no_grad()
    def apply(self):
        if any(m.maximum is None for m in self.meters):
            raise ValueError("missing column attention observations")
        # Count recomputed calls and column chunks separately from microbatches.
        peak = torch.cat([m.maximum for m in self.meters])
        values = peak.tolist()
        info = dict(
            version=COLUMN_VERSION,
            limit=COLUMN_LIMIT,
            maximum=values,
            visits=[m.visits for m in self.meters],
            clipped=_above(values, HEADS * COLUMNS, COLUMN_LIMIT),
        )
        _verify_columns(info, self.icl.batches)
        result = self.icl.apply()
        if info["clipped"]:
            _project(self.meters, peak, COLUMN_LIMIT)
        result["columns"] = info
        for meter in self.meters:
            meter.maximum = None
            meter.visits = 0
            meter.context = None
        self.updates += 1
        if self.updates == 1 or self.updates % 250 == 0:
            print(
                f"stage=column_attention head=class segment_update={self.updates}"
                f" sampled_max={max(values):.5g} limit={COLUMN_LIMIT}"
                f" heads_clipped={info['clipped']}",
                flush=True,
            )
        return result


def _project(meters, peak, limit):
    # FullMuon has scattered the three updated projections back into
    # their own views. Its next step repacks from these exact weights.
    factors = (limit / peak.clamp_min(limit)).sqrt().view(len(meters), HEADS, 1)
    for i, meter in enumerate(meters):
        for projection in (meter.block.q, meter.block.k):
            projection.weight.view(HEADS, -1).mul_(factors[i])
            projection.bias.view(HEADS, -1).mul_(factors[i])


@torch.no_grad()
def _apply(meters, *, classification):
    """Validate all layers together before correcting any of the packed projections."""
    batches = meters[0].batches
    if batches < 1 or any(m.maximum is None or m.batches != batches for m in meters):
        raise ValueError("missing attention observations")
    peak = torch.cat([m.maximum for m in meters])
    values = peak.tolist()
    count = _count(values, classification)
    if count:
        limit = LIMIT if classification else REGRESSION_LIMIT
        _project(meters, peak, limit)
    for meter in meters:
        meter.maximum = None
        meter.batches = 0
    return dict(version=VERSION, batches=batches, maximum=values, clipped=count)


def install(packet, windows):
    """Attach after restoration and warmup. Each fresh worker starts between updates."""
    if not required(packet):
        return
    for head in (True, False):
        window = windows[head]
        if (
            window.trainer.classification is not head
            or hasattr(window, "score_guard")
            or window.trainer.net.context_memory is not None
            or len(window.trainer.net.icl) < 2
        ):
            raise ValueError("invalid classifier or regression model for attention control")
    regression = windows[False].trainer.net
    if center_required(packet):
        windows[False].score_guard = CenteredRegressionGuard(regression)
        print(
            f"stage=precision head=reg policy={CENTER_VERSION} layers={len(regression.icl)}",
            flush=True,
        )
    else:
        windows[False].score_guard = RegressionGuard(regression.icl)
    net = windows[True].trainer.net
    windows[True].score_guard = (
        ClassifierGuard(net) if columns_required(packet) else HeadGuard(net.icl[0])
    )
    print(
        f"stage=attention policy={VERSION} support={TOKENS} classifier=0 limit={LIMIT}"
        f" regression={','.join(map(str, REGRESSION_LAYERS))} reg_limit={REGRESSION_LIMIT}",
        flush=True,
    )


def audit(records, by_group, *, columns=False, centered=False):
    """Check all applied updates against their own accumulation window and journal."""
    applied = set()
    batches = {True: 0, False: 0}
    steps = {True: 0, False: 0}
    affected = heads = 0
    peak = 0.0
    column_heads = column_affected = 0
    column_peak = 0.0
    for row in records:
        gid = row["gid"]
        key = row["classification"]
        batches[key] += 1
        verify(row, by_group.get(gid), batches[key], columns=columns, centered=centered)
        if row["stepped"]:
            if gid in applied:
                raise ValueError("duplicate attention receipt")
            applied.add(gid)
            data = row["qk_guard"]
            peak = max(peak, max(data["maximum"]))
            affected += int(data["clipped"] > 0)
            heads += data["clipped"]
            if columns and key:
                extra = data["columns"]
                column_peak = max(column_peak, max(extra["maximum"]))
                column_heads += extra["clipped"]
                column_affected += int(extra["clipped"] > 0)
            batches[key] = 0
            steps[key] += 1
    if not applied or applied != by_group.keys() or any(batches.values()):
        raise ValueError("incomplete attention evidence")
    result = dict(
        version=VERSION,
        steps=len(applied),
        affected=affected,
        heads=heads,
        peak=peak,
        classification=steps[True],
        regression=steps[False],
    )
    if centered:
        result["precision"] = dict(version=CENTER_VERSION, regression=steps[False])
    if columns:
        result["columns"] = dict(
            version=COLUMN_VERSION,
            limit=COLUMN_LIMIT,
            peak=column_peak,
            heads=column_heads,
            affected=column_affected,
            steps=steps[True],
        )
    return result
