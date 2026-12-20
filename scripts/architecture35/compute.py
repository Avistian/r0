"""Executed matmul counter for one #35 table, excluding checkpoint recomputation."""

from functools import lru_cache

from graph_supply import demand

from r0.modules import model

from .train import schedule


@lru_cache(maxsize=2048)
def forward(profile, arm, n, f, c, classification):
    cfg = model.TabICLv2Config(profile=profile, v2_layout=True, trunk=arm)
    d, _, _, _, row_layers, icl = cfg.dimensions
    total = demand.batch_forward_flops(n, f, c, classification, 1, schedule(n), profile=profile)

    def matmuls(q, k, width, *, scaled=False):
        linear = (6 * q + 2 * k) * width**2
        scores_and_values = 2 * q * k * width
        gate = 2 * 64 * width * q if scaled else 0
        # Both ICL versions run the same number of length embeddings.
        return 2 * (linear + scores_and_values + gate)

    if arm == "latent-row":

        def row(tokens, keys):
            return n * ((row_layers - 1) * matmuls(tokens, keys, d) + matmuls(4, keys, d))

        total += row(16, 16 + f) - row(4 + f, 4 + f)
    elif arm == "induced-icl":

        def block(q, k):
            return matmuls(q, k, 4 * d, scaled=True)

        queries = n - c
        m = cfg.context_slots
        total -= (icl - 1) * block(n, c) + block(queries, c)
        total += block(m + queries, c) + (icl - 2) * block(m + queries, m) + block(queries, m)
    return total


def rate(flops, seconds):
    if not (flops > 0 and 0 < seconds < float("inf")):
        raise ValueError("invalid measured interval")
    return 3 * flops / seconds / demand.PEAK
