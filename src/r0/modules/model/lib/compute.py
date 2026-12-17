"""Dense matmul FLOP convention for the compute-only A100 regression probe."""

import math

from r0.modules.model.lib.contracts import LearnerConfig


def training_rates(*, forward_flops: int, tables: int, seconds: float) -> dict[str, float]:
    if min(forward_flops, tables, seconds) <= 0 or not math.isfinite(seconds):
        raise ValueError("positive work and finite elapsed time required")
    rate = tables / seconds
    achieved = 3 * forward_flops * rate / 1e12
    return dict(tables_per_second=rate, tflops=achieved, mfu=achieved / 312)


def regression_flops(config: LearnerConfig, rows: int, features: int, context: int) -> int:
    """One multiply-add counts twice. Excludes softmax, norms, activations and recompute."""
    if not 0 < context < rows or not 1 <= features <= config.max_features:
        raise ValueError("invalid probe dimensions")
    d = config.cell_width
    w = 4 * d
    i = config.inducing_states

    def block(receivers: int, keys: int, width: int) -> int:
        # Q, output and both FFN projections cost 6d² per receiver. K,V cost 2d² per key.
        return 2 * ((6 * receivers + 2 * keys) * width**2 + 2 * receivers * keys * width)

    return (
        2 * rows * features * (d + 3 * d**2)
        + 2 * context * (d + w)
        + config.column_blocks * features * (block(i, context, d) + block(rows, i, d))
        + config.row_blocks * rows * block(features + 4, features + 4, d)
        + config.icl_blocks * block(rows, context, w)
        + (2 * (rows - context) * context * (5 * features + 1) if config.context_readout else 0)
        + 2 * (rows - context) * (w * 2 * w + 2 * w * 19)
    )
