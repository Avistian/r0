"""Bound optional CPU assistance across the entire long-stage producer farm.

Only split independent pairs. Every feature reduction stays in torch.cdist
in its original order, including for non-integral powers and ties.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from multiprocessing import get_context

import torch

THRESHOLD = 256_000_000
_ACTIVE = ContextVar("distance_team", default=None)


class Team:
    """One permit per reserved spare core, no queueing behind busy helpers."""

    def __init__(self, workers, spares):
        if (
            type(spares) is not int
            or not 1 <= spares <= 4
            or type(workers) is not int
            or workers < 1
            or workers + spares + 4 > 64
        ):
            raise ValueError("invalid CPU allocation for distance helpers")
        self.spares = spares
        ctx = get_context("fork")
        self.permits = ctx.BoundedSemaphore(spares)
        # One writer per worker. The parent reads only after all replies.
        self.counts = ctx.RawArray("Q", 2 * workers)

    def report(self):
        return dict(
            spares=self.spares,
            splits=sum(self.counts[::2]),
            extra_tasks=sum(self.counts[1::2]),
        )


@contextmanager
def helping(team, worker):
    """Enable the team for one producer without altering torch thread settings."""
    token = _ACTIVE.set((team, worker) if team is not None else None)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


@torch.inference_mode()
def _part(out, part, centers, p):
    if torch.get_num_threads() != 1:
        raise RuntimeError("nested thread pool in CPU distance evaluation")
    out.copy_(torch.cdist(part, centers, p))


def cdist(x, centers, p):
    """A large matrix can use up to three spare cores in addition to its worker."""
    active = _ACTIVE.get()
    if (
        active is None
        or not torch.is_inference_mode_enabled()
        or p in (1, 2)
        or x.ndim != 2
        or centers.ndim != 2
        or x.device.type != "cpu"
        or centers.device.type != "cpu"
        or x.dtype != torch.float32
        or centers.dtype != torch.float32
        or len(x) * centers.numel() < THRESHOLD
        or len(x) * len(centers) > (1 << 24)
    ):
        return torch.cdist(x, centers, p)
    team, worker = active
    borrowed = 0
    try:
        while borrowed < min(3, len(x) - 1) and team.permits.acquire(False):
            borrowed += 1
        if not borrowed:
            return torch.cdist(x, centers, p)
        out = x.new_empty((len(x), len(centers)))
        lanes = borrowed + 1
        first, *rest = zip(out.tensor_split(lanes), x.tensor_split(lanes), strict=True)
        with ThreadPoolExecutor(borrowed) as pool:
            jobs = [pool.submit(_part, target, block, centers, p) for target, block in rest]
            _part(*first, centers, p)
            for job in jobs:
                job.result()
        team.counts[2 * worker] += 1
        team.counts[2 * worker + 1] += borrowed
        return out
    finally:
        for _ in range(borrowed):
            team.permits.release()
