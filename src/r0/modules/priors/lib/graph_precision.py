"""Task-scoped precision for synchronous graph construction and frozen replay."""

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
import torch

from r0.modules.priors.lib.linear_versions import FP32_LINEAR

# Nested realization constructors validate their own equations from frozen
# Python floats. They must use the enclosing request's precision during both
# construction and decoding, without changing Torch's process-wide defaults.
_SINGLE = ContextVar("graph_fp32", default=False)


@contextmanager
def graph_precision(version: str) -> Generator[None]:
    token = _SINGLE.set(version == FP32_LINEAR)
    try:
        yield
    finally:
        _SINGLE.reset(token)


def graph_dtype() -> torch.dtype:
    return torch.float32 if _SINGLE.get() else torch.float64


def graph_storage() -> str:
    return "<f4" if _SINGLE.get() else "<f8"


def graph_numpy() -> type[np.float32] | type[np.float64]:
    return np.float32 if _SINGLE.get() else np.float64


def graph_distribution(law: str) -> str:
    """Bind floating draws and categorical probabilities to the graph version."""
    if _SINGLE.get() and law in ("normal", "random", "choice"):
        return f"{law}-fp32"
    return law
