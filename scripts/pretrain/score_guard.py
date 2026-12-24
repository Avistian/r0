"""Bound runaway attention scores on the metered classifier without changing inference.

Based on per-head post-update QK-Clip (Moonshot AI, Kimi K2, §2.1).
Our statistic samples the absolute scores of at most 32 support tokens per
table. It is not a bound on every score or a replacement for gradient clipping.
"""

import math

import torch

from . import plan

VERSION = "support-qk-clip-v1"
LIMIT = 100.0
TOKENS = 32
HEADS = 8
FIRST = 8_650_000


def required(packet):
    return plan.metered(packet) and packet["first"] >= FIRST


def _count(maxima):
    if (
        not isinstance(maxima, list)
        or len(maxima) != HEADS
        or any(type(v) is not float or not 0 <= v < math.inf for v in maxima)
    ):
        raise ValueError("invalid attention maxima")
    return sum(v > LIMIT for v in maxima)


def verify(row, recorded, batches):
    """Match the live receipt to the training journal and accumulation boundaries."""
    data = row.get("qk_guard")
    if not (row["stepped"] and row["classification"]):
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
        or data["clipped"] != _count(data["maximum"])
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
            raise ValueError("unexpected classifier support")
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

    @torch.no_grad()
    def apply(self):
        """One correction after the complete packed Muon update, before validation."""
        peak = self.maximum
        if peak is None or self.batches < 1:
            raise ValueError("missing attention observations")
        values = peak.tolist()
        count = _count(values)
        if count:
            factors = (LIMIT / peak.clamp_min(LIMIT)).sqrt()
            # FullMuon has scattered the three updated projections back into
            # their own views. Its next step repacks from these exact weights.
            for projection in (self.block.q, self.block.k):
                projection.weight.view(HEADS, -1).mul_(factors[:, None])
                projection.bias.view(HEADS, -1).mul_(factors[:, None])
        receipt = dict(version=VERSION, batches=self.batches, maximum=values, clipped=count)
        self.maximum = None
        self.batches = 0
        return receipt


def install(packet, windows):
    """Attach after restoration and warmup. Each fresh worker starts between updates."""
    if not required(packet):
        return
    window = windows[True]
    net = window.trainer.net
    if (
        window.trainer.classification is not True
        or windows[False].trainer.classification is not False
        or hasattr(window, "score_guard")
        or net.context_memory is not None
        or len(net.icl) < 2
    ):
        raise ValueError("invalid classifier for attention control")
    window.score_guard = HeadGuard(net.icl[0])
    print(
        f"stage=attention policy={VERSION} layer=icl.0 support={TOKENS} limit={LIMIT}", flush=True
    )


def audit(records, by_group):
    """Count only applied optimizer steps and require an independently recorded observation."""
    applied = set()
    batches = affected = heads = 0
    peak = 0.0
    for row in records:
        gid = row["gid"]
        batches += int(row["classification"])
        verify(row, by_group.get(gid), batches)
        if row["classification"] and row["stepped"]:
            if gid in applied:
                raise ValueError("duplicate attention receipt")
            applied.add(gid)
            data = row["qk_guard"]
            peak = max(peak, max(data["maximum"]))
            affected += int(data["clipped"] > 0)
            heads += data["clipped"]
            batches = 0
    if not applied or applied != by_group.keys() or batches:
        raise ValueError("incomplete attention evidence")
    return dict(version=VERSION, steps=len(applied), affected=affected, heads=heads, peak=peak)
