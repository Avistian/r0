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


def _count(maxima, classification):
    limit = LIMIT if classification else REGRESSION_LIMIT
    size = HEADS if classification else HEADS * len(REGRESSION_LAYERS)
    if (
        not isinstance(maxima, list)
        or len(maxima) != size
        or any(type(v) is not float or not 0 <= v < math.inf for v in maxima)
    ):
        raise ValueError("invalid attention maxima")
    return sum(v > limit for v in maxima)


def verify(row, recorded, batches):
    """Match the live receipt to the training journal and accumulation boundaries."""
    data = row.get("qk_guard")
    if not row["stepped"]:
        if "qk_guard" in row or recorded is not None:
            raise ValueError("unexpected attention update")
        return
    if (
        not isinstance(data, dict)
        or data != recorded
        or set(data) != {"version", "maximum", "batches", "clipped"}
        or data["version"] != VERSION
        or type(data["batches"]) is not int
        or data["batches"] != batches
        or batches <= 0
        or type(data["clipped"]) is not int
        or data["clipped"] != _count(data["maximum"], row["classification"])
    ):
        raise ValueError("unverified attention update")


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
        factors = (limit / peak.clamp_min(limit)).sqrt().view(len(meters), HEADS, 1)
        # FullMuon has scattered the three updated projections back into
        # their own views. Its next step repacks from these exact weights.
        for i, meter in enumerate(meters):
            for projection in (meter.block.q, meter.block.k):
                projection.weight.view(HEADS, -1).mul_(factors[i])
                projection.bias.view(HEADS, -1).mul_(factors[i])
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
    windows[False].score_guard = RegressionGuard(windows[False].trainer.net.icl)
    windows[True].score_guard = HeadGuard(windows[True].trainer.net.icl[0])
    print(
        f"stage=attention policy={VERSION} support={TOKENS} classifier=0 limit={LIMIT}"
        f" regression={','.join(map(str, REGRESSION_LAYERS))} reg_limit={REGRESSION_LIMIT}",
        flush=True,
    )


def audit(records, by_group):
    """Check all applied updates against their own accumulation window and journal."""
    applied = set()
    batches = {True: 0, False: 0}
    steps = {True: 0, False: 0}
    affected = heads = 0
    peak = 0.0
    for row in records:
        gid = row["gid"]
        key = row["classification"]
        batches[key] += 1
        verify(row, by_group.get(gid), batches[key])
        if row["stepped"]:
            if gid in applied:
                raise ValueError("duplicate attention receipt")
            applied.add(gid)
            data = row["qk_guard"]
            peak = max(peak, max(data["maximum"]))
            affected += int(data["clipped"] > 0)
            heads += data["clipped"]
            batches[key] = 0
            steps[key] += 1
    if not applied or applied != by_group.keys() or any(batches.values()):
        raise ValueError("incomplete attention evidence")
    return dict(
        version=VERSION,
        steps=len(applied),
        affected=affected,
        heads=heads,
        peak=peak,
        classification=steps[True],
        regression=steps[False],
    )
