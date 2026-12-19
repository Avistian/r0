"""Isolated wall time and Linux peak RSS for graph kernels, filters and full DAGs."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from r0.modules.generation import mixture_gate as gate
from r0.modules.generation import mixture_numeric
from r0.modules.generation import routing_signal as _signal

from . import forest, graph
from .demand import ROWS, context_size
from .measure import isolate


def _function(name, n, seed, optimized):
    from tabicl.prior.graph_lib._base import Context
    from tabicl.prior.graph_lib._config import PriorConfig
    from tabicl.prior.graph_lib._function import RandomFunction

    with graph.seeded(seed) as rng, graph._capture(independent=False, optimized=optimized, rng=rng):
        fn = RandomFunction(Context(config=PriorConfig(fct_types=name)), 512, 512)
        fit = min(n, graph.SLAB)
        start = time.monotonic()
        fn(torch.randn(fit, 512, generator=rng))
        calibrated = time.monotonic()
        output = torch.empty(n, 512)
        for part in output.split(graph.SLAB):
            part.copy_(fn(torch.randn_like(part, generator=rng)))
            if not torch.isfinite(part).all():
                raise graph.Refused("nonfinite mechanism output")
        return dict(
            fit_rows=fit,
            fit_s=calibrated - start,
            emit_s=time.monotonic() - calibrated,
            implementation=type(fn.fct_).__name__,
            mean=float(output[0].mean()),
        )


def _filter(name, n, seed, optimized):
    # The input table is already resident when the standalone filter timer starts.
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 512), dtype=np.float32)
    y = x[:, 0] + x[:, 1] + x[:, 2] * x[:, 3]
    classification = name.endswith("binary")
    if classification:
        y = (y >= 0).astype(np.int64)
    fit = min(context_size(n), graph.SLAB)
    start = time.monotonic()
    if name.startswith("routing"):
        train = min(2048, 2 * fit // 3)
        route = forest.signal if optimized else _signal
        score = route((int(classification), (x, y)), train=train, context=fit, fp32=True)[1]
        return dict(fit_rows=train, screen_rows=fit, fit_s=time.monotonic() - start, score=score)
    z = mixture_numeric(x[:fit], fit)
    method = forest.gate if optimized else gate
    pvalue, outcome = method(z, y[:fit], classification, fp32=True)
    return dict(fit_rows=fit, fit_s=time.monotonic() - start, outcome=outcome, pvalue=pvalue)


def measure(case):
    kind, name, n, seed, optimized = case
    if kind == "kernel":
        return _function(name, n, seed, optimized)
    if kind == "graph":
        q = graph.Request(seed, n, (0,) * 512, 2, name)
        sample = graph.draw(q, optimized=optimized)
        active = int(np.count_nonzero(np.ptp(sample.x[: q.fit_rows], axis=0)))
        return dict(
            nodes=sample.nodes,
            disjoint=sample.disjoint_graphs,
            fit_rows=min(n, graph.SLAB),
            active=active,
        )
    if kind == "filter":
        return _filter(name, n, seed, optimized)
    raise ValueError("unknown profile")


def cases(kinds, repeats, rows=ROWS, optimized=True):
    for i in range(repeats):
        for kind in kinds:
            names = graph.MECHANISMS
            if kind == "filter":
                names = ("oob-binary", "oob-regression", "routing-binary", "routing-regression")
            for name in names:
                for n in rows:
                    yield kind, name, n, 10110 + i, optimized


def run(kinds, repeats, *, workers, rows=ROWS, optimized=True, timeout=300, memory=4096):
    for case, record in isolate(
        measure,
        cases(kinds, repeats, rows, optimized),
        workers=workers,
        timeout=timeout,
        memory=memory,
    ):
        kind, name, n, seed, optimized = case
        yield dict(
            version=graph.VERSION,
            kind=kind,
            mechanism=name,
            rows=n,
            width=512,
            seed=seed,
            optimized=optimized,
            **record,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--memory", type=int, default=4096, help="Additional MiB per child")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument(
        "--kinds",
        nargs="+",
        choices=("kernel", "filter", "graph"),
        default=("kernel", "filter", "graph"),
    )
    args = parser.parse_args()
    graph.install(args.upstream)
    for result in run(
        args.kinds,
        args.repeat,
        workers=args.workers,
        optimized=not args.baseline,
        timeout=args.timeout,
        memory=args.memory,
    ):
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
