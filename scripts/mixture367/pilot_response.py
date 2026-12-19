"""FP32 versions of the seven #367 responses. #366 retains its original random streams."""

from functools import partial

import numpy as np
from response import FAMILIES, SETTINGS

from r0.modules.generation import mixture_numeric

F = np.float32
GRAPH = FAMILIES[0]


def uniform(rng, low, high, size=None):
    return F(low) + (F(high) - F(low)) * rng.random(size, dtype=F)


def quantiles(values, fractions):
    # NumPy's linear interpolation can promote the sorted sample to float64.
    ordered = np.sort(values)
    position = fractions * F(len(ordered) - 1)
    lo = position.astype(np.int64)
    hi = np.minimum(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo.astype(F))


def shaped(x, i, mode, context):
    rng = np.random.default_rng([37205, i])
    cols = rng.permutation(x.shape[1])
    if mode == "narrow":
        return x[:, cols[: int(rng.integers(2, 5))]]
    x = x.copy()
    z = mixture_numeric(x, context)
    if mode == "tail":
        for col in cols[: max(1, int(0.7 * len(cols)))]:
            if len(np.unique(x[:context, col])) > 10:
                x[:, col] = np.expm1(np.clip(z[:, col] * uniform(rng, 0.5, 1.4), -6, 6))
    elif mode == "masked":
        selected = cols[1 : 1 + max(1, len(cols) // 2)]
        risk = 1 + 0.8 * np.tanh(z[:, cols[0]])
        rate = rng.choice(np.array([0.012, 0.055, 0.18, 0.5], dtype=F))
        mask = rng.random((len(x), len(selected)), dtype=F) < np.minimum(0.95, risk[:, None] * rate)
        x[:, selected] = np.where(mask, np.nan, x[:, selected])
    else:
        raise ValueError("unrecognized pilot shape")
    return x


def _terms(x, context, rng):
    """Choose the four signal columns with bounded context statistics on long tables."""
    long = len(x) > 4096
    if long and not 1 <= context <= 4096:
        raise ValueError("long responses must calibrate on at most 4096 rows")
    fit = x[:context] if long else x
    z = np.tanh(mixture_numeric(fit, context) * 0.8)
    spread = z[:context].std(0)
    pool = np.flatnonzero(spread >= np.median(spread))
    idx = rng.choice(pool, 4, replace=len(pool) < 4)
    signs = rng.choice([-1, 1], 4).astype(F)
    if not long:
        return (z[:, idx] * signs).T

    # Keep the full fitting width for NumPy's FP32 reduction order. Only
    # four columns need to be normalized in each subsequent row block.
    scale = np.maximum(1, np.nanmax(np.abs(fit), axis=0))
    scaled = np.clip(fit / scale, -1e8, 1e8)
    mu = np.nanmean(scaled, axis=0)[idx]
    sigma = np.maximum(np.nanstd(scaled, axis=0), 1e-12)[idx]
    out = np.empty((len(x), 4), dtype=F)
    out[:context] = z[:, idx] * signs
    for start in range(context, len(x), 4096):
        part = slice(start, start + 4096)
        raw = np.clip(x[part, idx] / scale[idx], -1e8, 1e8)
        values = np.clip((np.where(np.isnan(raw), mu, raw) - mu) / sigma, -1e4, 1e4)
        out[part] = np.tanh(values * 0.8) * signs
    return out.T


def response(x, y, i, family, context, *, classes=None, setting=None, assigned=None):
    """History also uses the original unmasked law for five non-graph, non-factor responses."""
    if family not in FAMILIES:
        raise ValueError("unsupported pilot response")
    if classes is not None and (not i % 3 or classes not in (2, 3)):
        raise ValueError("invalid supplemental classes")
    if assigned is not None and (
        not i % 3 or classes is not None or type(assigned) is not int or not 2 <= assigned <= 10
    ):
        raise ValueError("invalid live classification slot")
    if family == GRAPH and not i % 3:
        return y
    curved = setting is None
    if not curved and family == "factor":
        raise ValueError("factor requires the curved pilot response")
    address = [36711, i] if curved else [36602, i, FAMILIES.index(family)]
    rng = np.random.default_rng(address)
    a, b, c, d = _terms(x, context, rng)
    if curved:
        if family == GRAPH:
            effect = uniform(rng, -1, 1, 10)[y]
            nonlinear = effect + 0.6 * b * c
        elif family == "additive":
            nonlinear = np.abs(a) + np.sin(2 * b) + 0.4 * d
        elif family == "quadratic":
            nonlinear = 1.5 * b * c - 0.8 * d**2
        elif family == "periodic":
            nonlinear = np.sin(uniform(rng, 2, 6) * a + b)
        elif family == "soft-routing":
            nonlinear = np.tanh(5 * c) * (a - b)
        elif family == "partition":
            nonlinear = np.where(c > 0, np.sign(b), np.sign(d))
        else:
            nonlinear = np.tanh(a + b) * np.tanh(c + d)
        signal = a + 0.55 * b + 0.3 * c + 0.1 * d + uniform(rng, 0.25, 1.35) * nonlinear
        noise = uniform(rng, 0.03, 0.22)
    else:
        _, noise, _ = SETTINGS[setting]
        signal = a + 0.65 * b + 0.35 * c + 0.2 * d
        if family == "quadratic":
            signal += 1.2 * b * c - 0.8 * d**2
        elif family == "periodic":
            signal += 0.65 * np.sin(4 * a + 2 * b)
        elif family == "soft-routing":
            signal += 0.85 * np.tanh(4 * c) * (a - b)
        elif family == "partition":
            signal += 0.9 * np.where(c > 0, np.sign(b), np.sign(d))
    signal += noise * rng.standard_normal(len(x), dtype=F)
    if not i % 3:
        return signal
    k = int(rng.integers(2, 11)) if classes is None else classes
    if assigned is not None:
        k = assigned
    if curved:
        mass = rng.standard_gamma(1.5, k, dtype=F)
        if not np.isfinite(mass.sum()) or mass.sum() <= 0:
            raise ValueError("invalid pilot class mass")
        fractions = (F(0.4 / k) + 0.6 * (mass / mass.sum())).cumsum()[:-1]
    else:
        fractions = np.arange(1, k, dtype=F) / k
    edges = quantiles(signal[:context], fractions)
    return rng.permutation(k)[np.searchsorted(edges, signal)]


def history(x, y, row, context, *, assigned=None, schema=None):
    """Apply History's pinned breadth settings (10/5/0 classification and 200/5/25 regression)."""
    family, i, setting = row["family"], row["address"], row["setting"]
    target_for = partial(response, assigned=assigned)
    if family == GRAPH and (not i % 3 or row["signal"] >= 0.10):
        return x, y, "native"
    if family in (GRAPH, "factor"):
        return x, target_for(x, y, i, family, context), "curved"

    # The historical pair law uses the curved response for additive and periodic.
    paired = None if family in ("additive", "periodic") else setting
    rng = np.random.default_rng([36751, i])
    # Preserve the order of the level-two noise draws before choosing the shape.
    uniform(rng, 0.02, 0.46)
    if i % 3:
        rng.random(len(y), dtype=F)
        rng.choice(y[:context], size=len(y))
    else:
        rng.standard_normal(len(y), dtype=F)
    op = rng.random(dtype=F)
    permutation = None
    if op < 0.08:
        width = int(rng.integers(1, min(4, x.shape[1]) + 1))
        cols = rng.choice(x.shape[1], width, replace=False)
        if width != x.shape[1]:
            order = np.random.default_rng([36752, i]).permutation(x.shape[1])
            counts = [len(np.unique(x[:context, j])) for j in order]
            cols = order[np.argsort(-np.array(counts), kind="stable")[:4]]
            altered = x[:, cols]
            return altered, target_for(altered, y, i, family, context, setting=paired), "narrow"
        permutation = tuple(map(int, cols))
        altered = x[:, cols]
    elif op < 0.22:
        # Reuse the output buffer for draws. The rate is drawn after all
        # uniforms, in the same order as the 4k pilot.
        altered = np.empty(x.shape, dtype=F)
        for start in range(0, len(x), 4096):
            part = altered[start : start + 4096]
            rng.random(part.shape, dtype=F, out=part)
        rate = uniform(rng, 0.002, 0.09)
        for start in range(0, len(x), 4096):
            span = slice(start, start + 4096)
            altered[span] = np.where(altered[span] < rate, np.nan, x[span])
    elif op < 0.32:
        altered = x.copy()
        for j in rng.choice(x.shape[1], max(1, x.shape[1] // 6), replace=False):
            cuts = quantiles(x[:context, j], rng.random(int(rng.integers(1, 10)), dtype=F))
            ordered = np.sort(cuts)
            for start in range(0, len(x), 4096):
                part = slice(start, start + 4096)
                altered[part, j] = np.searchsorted(ordered, x[part, j])
    else:
        altered = x
    if altered is not x and not np.array_equal(altered[:context], x[:context], equal_nan=True):
        operation = "masked" if np.isnan(altered[:context]).any() else "quantized"
        # A draw that keeps every column can still permute a narrow table.
        # Preserve the old return contract for callers without typed metadata.
        if permutation is not None and schema is not None:
            schema["column_order"] = permutation
            operation = "permuted"
        return altered, target_for(x, y, i, family, context, setting=paired), operation
    if not i % 3 and np.random.default_rng([36832, i]).random(dtype=F) < 0.25:
        target = target_for(x, y, i, family, context, setting=paired)
        rng = np.random.default_rng([36751, i])
        fraction = uniform(rng, 0.02, 0.28)
        noise = rng.standard_normal(len(y), dtype=F) * np.std(target[:context]) * fraction * 2
        return x, target + noise, "noisy"
    return x, target_for(x, y, i, family, context, setting=setting), "unmasked"
