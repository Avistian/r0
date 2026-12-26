"""Specializations for the many short categorical projections in a wide graph."""

from functools import lru_cache
from unittest.mock import patch

import numpy as np
import torch


def inspect_at_source(transform, inspect, node, inputs, n):
    """Stop as soon as the target converter emits a failed support.

    In the pinned graph the emitted target does not depend on converters
    which follow it on the same node. The temporary hook cannot reach the
    separate calibration pass or an unrelated node.
    """
    if "y" not in node.converters_:
        return transform(node, inputs, n)
    target = node.converters_["y"]
    convert = target._transform

    def checked(x):
        latent, y = convert(x)
        inspect(y.reshape(-1).numpy())
        return latent, y

    with patch.object(target, "_transform", checked):
        return transform(node, inputs, n)


def post_process(post, values, indices, points, discrete):
    """Fit on the complete calibration slab, then evaluate discrete maps once per level.

    A smaller matrix can select a different GEMM kernel. Keep the original
    number of rows for floating-point projections, even for repeated inputs.
    """
    table = getattr(post, "_r0_levels", None)
    if table is not None:
        return table.index_select(0, indices)
    if not post.fitted:
        post._fit(values)
        post.fitted = True
    operation = post.fct_
    if not isinstance(operation, discrete) or len(points) >= len(values):
        return operation(values)
    if not operation.fitted:
        operation._fit(values)
        operation.fitted = True
    # Tree leaf lookups and discrete target lookups use no per-row randomness.
    # Preserve the pin's special matrix-multiplication branch for p=2.
    if getattr(operation, "p_", None) == 2:
        return operation(values)
    table = post._r0_levels = operation(points)
    return table.index_select(0, indices)


@lru_cache(maxsize=256)
def _ranks(n):
    return 0.1 / np.log(n + 1), torch.arange(1, n + 1, dtype=torch.float32).log(), float(np.sqrt(n))


def _weights(obj, n, generator):
    """One random permutation of a normalized power-law vector, with Gaussian log noise."""
    floor, ranks, norm = _ranks(n)
    draw = obj.sampler.numerical
    decay = draw(
        "simple_random_weights_decay_rate", floor, 6, use_log=True, boundary_mass=True, size=1
    )
    scale = draw("simple_random_weights_std_scale", 0.0001, 10, use_log=True, size=1)
    return _project(n, ranks, norm, generator, float(scale[0]), float(decay[0]))


def _project(n, ranks, norm, generator, scale, decay):
    z = torch.randn(1, n, generator=generator)
    z.mul_(scale).sub_(ranks.mul(decay))
    permuted = z.index_select(1, torch.randperm(n, generator=generator))
    p = permuted.softmax(dim=1)
    return p.div_(p.norm(dim=1, keepdim=True)).mul_(norm)


@lru_cache(maxsize=64)
def _meta_constants(n):
    floor, ranks, norm = _ranks(n)
    lo = np.log(floor)
    return lo, np.log(6) - lo, ranks, norm


_LOG_MIN = np.log(0.1)
_LOG_SPAN = np.log(10_000.0) - _LOG_MIN
_LOG_NOISE = np.log(0.0001)
_NOISE_SPAN = np.log(10.0) - _LOG_NOISE


def _meta_draw(stream):
    # Each fresh meta parameter has an independent mean and log-uniform concentration.
    mean = stream.random()
    concentration = np.exp(_LOG_MIN + _LOG_SPAN * stream.random())
    return stream.beta(mean * concentration, (1 - mean) * concentration)


def _fresh_probabilities(n, seed, generator):
    """Evaluate the two one-element draws without constructing a nested prior."""
    stream = np.random.default_rng(seed)
    lo, span, ranks, norm = _meta_constants(n)
    u = 1.2 * _meta_draw(stream) - 0.1
    decay = np.exp(lo + span * min(1.0, max(0.0, u)))
    noise = np.exp(_LOG_NOISE + _NOISE_SPAN * _meta_draw(stream))
    weights = _project(n, ranks, norm, generator, float(noise), float(decay)).squeeze(0)
    return weights.div_(weights.sum())


def meta_choice(original, legacy, generator):
    """Specialize only the pinned prior's default fresh categorical draws.

    The historical cache reads the bare name and writes a suffixed key. Preserve
    that distinction even for repeated names. Only deterministic constants may
    be shared across draws. The local legacy stream supplies the new PCG seed
    and the final quantile, in that order.
    """

    def choose(sampler, name, n_categories, mode="meta"):
        if (
            mode != "meta"
            or sampler.config.meta_sampling_mode != "meta"
            or sampler.config.use_corrected_cat_meta_sampling
            or type(n_categories) is not int
            or not 1 <= n_categories <= 64
            or name in sampler.globals
        ):
            return original(sampler, name, n_categories, mode)
        p = _fresh_probabilities(n_categories, legacy.randint(2**31 - 1), generator)
        sampler.globals[name + "__meta_weights"] = p
        # Softmax guarantees nonnegative weights. Retain the full double-precision
        # CDF and right-sided boundary rule of a scalar weighted RandomState choice.
        cuts = p.numpy().cumsum(dtype=np.float64)
        if not abs(cuts[-1] - 1.0) < 0.00034:
            return legacy.choice(np.arange(n_categories), p=p.numpy())
        cuts /= cuts[-1]
        return cuts.searchsorted(legacy.rand(), side="right")

    return choose


def _copy(config):
    # The source makes a shallow PriorConfig copy for each component.
    clone = object.__new__(type(config))
    clone.__dict__ = vars(config).copy()
    return clone


def specialize(stack, rng):
    from tabicl.prior.graph_lib import _base, _config, _converter, _function
    from tabicl.prior.graph_lib._weights import SimpleRandomWeights

    transform = _converter.CategoricalConverter._transform
    sample = SimpleRandomWeights.sample
    discrete = (_function.RandomDiscretizationFunction, _function.RandomTreeFunction)

    def convert(fn, x):
        if fn.mode != "neighbor_func":
            return transform(fn, x)
        values, codes = fn.disc(x)
        levels = post_process(fn.post_func, values, codes.flatten(), fn.disc.centers_, discrete)
        return levels, codes

    def weights(obj, n_batch, n):
        if n_batch != 1:
            return sample(obj, n_batch, n)
        return _weights(obj, n, rng)

    stack.enter_context(torch.inference_mode())
    if _config.PriorConfig.meta_sampling_mode == "meta":
        sampler = _base.GlobalSampler
        choose = meta_choice(sampler.categorical, _base.np.random, rng)
        stack.enter_context(patch.object(sampler, "categorical", choose))
    stack.enter_context(patch.object(_config.PriorConfig, "__copy__", _copy, create=True))
    stack.enter_context(patch.object(_converter.CategoricalConverter, "_transform", convert))
    stack.enter_context(patch.object(SimpleRandomWeights, "sample", weights))
