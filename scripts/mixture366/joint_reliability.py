"""Fixed-sample pass probability and paired discordance for the primary comparison."""

from math import comb

from joint_validation import BLOCKS, DEVELOPMENT


def tail(k, n, p):
    return sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1))


def lower(k, n):
    if not 0 <= k <= n or n < 1:
        raise ValueError("invalid success count")
    if not k:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if tail(k, n, mid) < 0.05:
            lo = mid
        else:
            hi = mid
    return lo


def reliability(blocks):
    planned = set(range(DEVELOPMENT, BLOCKS))
    if not blocks.keys() <= planned:
        raise ValueError("expected reserved inventories")
    if blocks.keys() != planned:
        return dict(status="incomplete")
    result = dict(status="complete")
    for name in ["balanced", "control"]:
        k = sum(b[name]["pass"] for b in blocks.values())
        result[name] = dict(passed=k, total=len(blocks), lower95=lower(k, len(blocks)))
    wins = sum(b["balanced"]["pass"] and not b["control"]["pass"] for b in blocks.values())
    losses = sum(not b["balanced"]["pass"] and b["control"]["pass"] for b in blocks.values())
    result["paired"] = dict(wins=wins, losses=losses, one_sided_p=tail(wins, wins + losses, 0.5))
    return result
