"""CPU supply for the paper-scale, three-stage TabICLv2 learner."""

from .demand import context_size, forward_flops, tables_per_second

__all__ = ["context_size", "forward_flops", "tables_per_second"]
