"""Dense matmuls in TabICLv2.forward_tables, one full table per example."""

from r0.modules.model import TabICLv2Config

BATCH_COUNTER = "scheduled-matmul-v1"
PEAK = 312e12
STAGES = (4096, 25000, 60000)
ROWS = (4096, 10000, 10240, 25000, 60000)


def context_size(rows):
    return max(3 * rows // 4, rows - 12000)


def forward_flops(rows, features, context, classification, *, profile="paper", pooled=False):
    """Match the model's matmuls including the two QASSMax gates, excluding recompute."""
    if (
        any(type(n) is not int for n in (rows, features, context))
        or not 1 <= features <= 512
        or not 0 < context <= 48000
        or not 0 < rows - context <= 12000
    ):
        raise ValueError("outside learner shape envelope")
    d, _, m, cols, row_layers, icl = TabICLv2Config(profile=profile, v2_layout=True).dimensions
    w = 4 * d

    def block(q, k, width, copies, *, scale=False):
        projections = (6 * q + 2 * k) * width**2
        attention = 2 * q * k * width
        gate = 2 * 64 * width * q * copies + 64 * (1 + width) if scale else 0
        return 2 * ((projections + attention) * copies + gate)

    # The grouping is a rolling window, preserving every column.
    grouping = 2 * rows * features * 3 * d
    columns = cols * (block(m, context, d, features, scale=True) + block(rows, m, d, features))
    tokens = features + 4
    across = (row_layers - 1) * block(tokens, tokens, d, rows)
    across += block(4 if pooled else tokens, tokens, d, rows)
    examples = icl * block(rows, context, w, 1, scale=True)
    labels = 0 if classification else 2 * context * (d + w)
    outputs = 10 if classification else 999
    decoder = 2 * (rows - context) * 2 * w * (w + outputs)
    return grouping + columns + across + examples + labels + decoder


def batch_forward_flops(
    rows, features, context, classification, batch, schedule, *, profile="paper"
):
    """Executed forward matmuls in one scheduled batch, excluding recomputation."""
    if type(batch) is not int or batch < 1:
        raise ValueError("invalid batch")
    total = batch * forward_flops(
        rows, features, context, classification, profile=profile, pooled=schedule.pooled
    )
    d, _, m, cols, _, icl = TabICLv2Config(profile=profile, v2_layout=True).dimensions
    w = 4 * d
    tiles = (features + schedule.columns - 1) // schedule.columns
    # Each length embedding runs once per tile in columns and once per batch in ICL.
    total += 2 * 64 * (cols * (tiles - batch) * (1 + d) + icl * (1 - batch) * (1 + w))
    if schedule.compact_queries:
        # Q projection and its gate run once per tile. The final ICL update
        # keeps all context K/V but no longer updates the support receivers.
        total -= 2 * cols * m * (batch * features - tiles) * (d**2 + 2 * 64 * d)
        total -= 2 * batch * context * (6 * w**2 + 2 * context * w + 2 * 64 * w)
    return total


def tables_per_second(rows, features, mfu, *, pooled=False):
    """Use the cheaper specialist, so the clock never grants extra time for regression."""
    if not 0 < mfu <= 1:
        raise ValueError("invalid MFU")
    return PEAK * mfu / (3 * forward_flops(rows, features, context_size(rows), True, pooled=pooled))
