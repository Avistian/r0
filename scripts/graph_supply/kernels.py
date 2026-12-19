"""CPU evaluation kernels for sampled, immutable graph parameters."""

import math

import torch


def quadratic(transform, *, scratch=64 << 20):
    """Bound the quadratic contraction temp without splitting either reduction.

    With no optional contraction planner, Torch can allocate rows x outputs
    x augmented inputs. Slice the independent row axis only. Call the verified
    transform with its original fitted state, including the affine feature.
    """

    def tiled(layer, data):
        weights = layer.tensor_3d_
        per_row = weights.shape[0] * weights.shape[1] * weights.element_size()
        if len(data) * per_row <= scratch:
            return transform(layer, data)
        height = 1 << (max(1, scratch // per_row).bit_length() - 1)
        result = data.new_empty((len(data), weights.shape[0]))
        for source, target in zip(data.split(height), result.split(height), strict=True):
            target.copy_(transform(layer, source))
        return result

    return tiled


def aggregate(layer, inputs, *, scratch=16 << 20):
    """Fill one parent stack in draw order and bound logsumexp's temporary matrix."""
    n = len(inputs[0])
    width = layer.out_features
    depth = len(inputs)
    values = inputs[0].new_empty((depth, n, width))
    for slot, function, data in zip(values, layer.funcs_, inputs, strict=True):
        part = function(data)
        if part.shape != slot.shape or part.dtype != slot.dtype:
            raise ValueError("unexpected parent projection shape or precision")
        slot.copy_(part)
        del part
    if layer.op_type_ == "sum":
        return values.sum(dim=0)
    if layer.op_type_ == "product":
        return values.prod(dim=0)
    if layer.op_type_ == "max":
        return values.max(dim=0).values
    if layer.op_type_ != "logsumexp":
        raise ValueError("unrecognized parent aggregation")
    # Keep every reduction complete. Tile in multiples of the CPU vector
    # size to retain the same vector and scalar tails as the full reduction.
    step = max(1, scratch // (depth * values.element_size() * 256)) * 256
    cols = values.flatten(1)
    output = values.new_empty(n * width)
    for start in range(0, n * width, step):
        stop = start + step
        tile = cols[:, start:stop].contiguous()
        torch.logsumexp(tile, dim=0, out=output[start:stop])
    return output.view(n, width)


def leaves(tree, indices, *, scratch=8 << 20):
    """Tile only rows. Preserve the upstream reduction over trees, including its order."""
    values = tree.leaf_values_
    count, nodes, width = values.shape
    out = values.new_empty((len(indices), width))
    tile = max(1, scratch // (count * width * values.element_size()))
    offsets = nodes * torch.arange(count)
    flat = values.flatten(0, 1)
    for start in range(0, len(out), tile):
        ids = (indices[start : start + tile] + offsets).flatten()
        gathered = flat.index_select(0, ids).view(-1, count, width)
        torch.mean(gathered, dim=1, out=out[start : start + tile])
    return out


def evaluate_tree(tree, x):
    """The small integer leaf codes fit exactly in FP32, even with seven splits."""
    splits = x.index_select(1, tree.split_dims_) > tree.split_points_
    addresses = (
        splits.view(len(x), tree.n_trees_, tree.depth_).float() @ tree.idx_multipliers_.float()
    )
    return leaves(tree, addresses.long())


_FOURTH = None
_SIMD = None
_CHOOSE = None


def enable_simd():
    """Compile before forking. Link without fast-math to preserve process FP settings."""
    import ctypes as c
    import subprocess
    from pathlib import Path
    from tempfile import TemporaryDirectory

    global _SIMD, _CHOOSE, _FOURTH
    if _SIMD is not None:
        return
    with TemporaryDirectory() as work:
        source = Path(__file__).with_name("shortlist.c").resolve()
        subprocess.run(
            [
                "gcc",
                "-c",
                "-O3",
                "-march=native",
                "-fPIC",
                "-ffast-math",
                "-fopenmp-simd",
                str(source),
                "-o",
                "shortlist.o",
            ],
            cwd=work,
            check=True,
            timeout=60,
        )
        so = Path(work) / "shortlist.so"
        subprocess.run(
            ["gcc", "-shared", "shortlist.o", "-lm", "-o", str(so)],
            cwd=work,
            check=True,
            timeout=60,
        )
        lib = c.CDLL(str(so))
        fn = lib.shortlist
        fn.argtypes = [c.c_void_p] * 3 + [c.c_size_t] * 3 + [c.c_float]
        fn.restype = None
        choose = lib.choose
        choose.argtypes = [*fn.argtypes, c.c_float]
        choose.restype = c.c_size_t
        fourth = lib.fourth
        fourth.argtypes = fn.argtypes[:-1]
        fourth.restype = None
        _FOURTH = fourth
        _CHOOSE = choose
        _SIMD = fn


def _validate(x, centers, p):
    if _SIMD is None:
        raise RuntimeError("initialize the CPU distance kernel before sampling")
    if (
        x.ndim != 2
        or centers.ndim != 2
        or x.shape[1] != centers.shape[1]
        or any(t.device.type != "cpu" or t.dtype != torch.float32 for t in (x, centers))
        or not 0.5 <= p <= 4
    ):
        raise ValueError("unexpected distance operands")


def _distance(x, centers, p):
    _validate(x, centers, p)
    x, centers = x.contiguous(), centers.contiguous()
    out = x.new_empty((len(x), len(centers)))
    _SIMD(out.data_ptr(), x.data_ptr(), centers.data_ptr(), *out.shape, x.shape[1], p)
    return out.pow_(1 / p)


def _small(x, centers, p):
    # torch has specialized paths for 1 and 2. Short vectors rarely amortize staging.
    return p in (1, 2) or x.size(1) < 16 or len(centers) < 2 or len(x) * centers.numel() < 2_000_000


def _margin(width):
    # Include summation order and log/power rounding in the guard band.
    return 32 * (width + 16) * torch.finfo(torch.float32).eps


def _dense(x, centers, p):
    """Reuse exact distances, without changing screening or the low-mass tail."""
    repeated = _repeated(x)
    if repeated is None:
        return torch.cdist(x, centers, p)
    rows, inverse = repeated
    return torch.cdist(rows, centers, p).index_select(0, inverse)


def _refine(x, centers, p, keep, *, dist=None):
    """Evaluate the exact distance only for candidate pairs, preserving tie order."""
    if keep.sum() * 4 > keep.numel():
        return _dense(x, centers, p)
    if dist is None:
        dist = x.new_full(keep.shape, torch.inf)
    # Frequent winners are cheaper as contiguous submatrices than as a
    # separate gathered pair of vectors for every row.
    if len(x) * centers.numel() >= 10_000_000:
        common = keep.sum(0) * 4 >= 3 * len(x)
        if common.any():
            dist[:, common] = torch.cdist(x, centers[common], p)
            keep[:, common] = False
    rows, cols = torch.where(keep)
    tile = max(1, (1 << 20) // x.size(1))
    for j in range(0, len(rows), tile):
        r, c = rows[j : j + tile], cols[j : j + tile]
        dist[r, c] = torch.cdist(x[r, None], centers[c, None], p).flatten()
    return dist


def _nonfinite_nearest(x, centers, p):
    # For p other than 1 and 2, NaN always wins torch.argmin. Any infinite
    # query against finite centers is equally distant from all of them.
    if torch.isinf(centers).any():
        return torch.cdist(x, centers, p).argmin(-1)
    bad = torch.isnan(centers).any(1)
    indices = torch.zeros(len(x), dtype=torch.int64)
    if bad.any():
        indices[~torch.isnan(x).any(1)] = torch.where(bad)[0][0]
    else:
        valid = torch.isfinite(x).all(1)
        if valid.any():
            indices[valid] = nearest(x[valid], centers, p)
    return indices


def _repeated(x):
    """Factor exactly repeated FP32 rows, only when a small sample predicts reuse."""
    import numpy as np

    if len(x) < 128:
        return None
    # Compare byte strings so subnormals, signed zeros and NaNs never coalesce.
    first = x[:64].detach().contiguous().numpy().view(np.dtype((np.void, 4 * x.size(1))))
    if np.unique(first).size > 56:
        return None
    keys = x.detach().contiguous().numpy().view(first.dtype).reshape(-1)
    _, ids, inverse = np.unique(keys, return_index=True, return_inverse=True)
    if 2 * len(ids) > len(x):
        return None
    return x.index_select(0, torch.from_numpy(ids)), torch.from_numpy(inverse)


def nearest(x, centers, p):
    _validate(x, centers, p)
    if p in (1, 2) or len(centers) < 2 or len(x) * centers.numel() < 12_000:
        return torch.cdist(x, centers, p).argmin(-1)
    if len(x) * centers.numel() >= 500_000:
        repeated = _repeated(x)
        if repeated is not None:
            rows, inverse = repeated
            return nearest(rows, centers, p).index_select(0, inverse)
    if not torch.isfinite(x).all() or not torch.isfinite(centers).all():
        return _nonfinite_nearest(x, centers, p)
    m, width = x.shape
    if m * centers.numel() >= 500_000:
        if torch.equal(centers, centers[:1].expand_as(centers)):
            return torch.zeros(m, dtype=torch.int64)
        if torch.equal(x, x[:1].expand_as(x)):
            return torch.cdist(x[:1], centers, p).argmin(-1).expand(m)
    if width >= 96 and m * centers.numel() >= 4_000_000:
        # Large spreads contribute first, so uncompetitive centers can stop
        # after a small prefix. Exact tie handling retains the original axes.
        lo, hi = torch.aminmax(centers, dim=0)
        order = (hi - lo).argsort(descending=True)
        a = x.index_select(1, order)
        screen = centers.index_select(1, order)
    else:
        a = (x.T if width <= 16 else x).contiguous()
        screen = centers.contiguous()
    indices = torch.empty(m, dtype=torch.int64)
    uncertain = _CHOOSE(
        indices.data_ptr(),
        a.data_ptr(),
        screen.data_ptr(),
        m,
        len(centers),
        width,
        p,
        _margin(width),
    )
    if uncertain:
        rows = indices < 0
        points = x[rows]
        if uncertain * centers.numel() >= 1_000_000 and len(centers) >= 16:
            boxed = _box_distances(points, centers, p)
            if boxed is not None:
                indices[rows] = boxed.argmin(-1)
                return indices
        if uncertain * centers.numel() < 8_000_000:
            indices[rows] = torch.cdist(points, centers, p).argmin(-1)
        else:
            d = _distance(points, centers, p)
            radius = d.amin(1, keepdim=True) * (1 + _margin(width))
            keep = (d <= radius.clamp_min(1.0e-10)) | ~torch.isfinite(radius)
            indices[rows] = _refine(points, centers, p, keep).argmin(-1)
    return indices


def evaluate_disc(fn, x):
    return fn.targets_[nearest(x, fn.centers_, fn.p_)]


def evaluate_neighbor(fn, x):
    indices = nearest(x, fn.centers_, fn.p_)
    return fn.centers_[indices], indices[:, None]


def _box_distances(x, centers, p):
    """Collapse only rows with coincident FP32 lower and upper distance bounds.

    An extreme coordinate can dominate every center. For p other than 1
    and 2, cdist uses the same componentwise absolute-power reduction for
    every pair. Bound its operands with the coordinate extrema of the box.
    """
    lo, hi = torch.aminmax(centers, dim=0)
    if x[:32].abs().amax() < 1e4 * torch.maximum(lo.abs(), hi.abs()).amax():
        return None
    zero = x.new_zeros(1, x.shape[1])
    near = torch.maximum(lo - x, x - hi).clamp_min_(0)
    far = torch.maximum((x - lo).abs(), (x - hi).abs())
    low = torch.cdist(near, zero, p)
    high = torch.cdist(far, zero, p)
    same = (low == high).flatten()
    if not same.any():
        return None
    out = low.expand(len(x), len(centers)).clone()
    if not same.all():
        out[~same] = torch.cdist(x[~same], centers, p)
    return out


def _dense_em(x, centers, p):
    """Only specialize exact FP32 exponent 4, including values rounding to 4.

    Subtract in FP32 before squaring twice. Preserve the cdist path for
    general powers and for categorical argmin where rounding can break ties.
    """
    import ctypes

    if len(x) * centers.numel() < 32_000_000 or ctypes.c_float(p).value != 4.0:
        return _dense(x, centers, p)
    _validate(x, centers, p)
    x, centers = x.contiguous(), centers.contiguous()
    out = x.new_empty((len(x), len(centers)))
    _FOURTH(out.data_ptr(), x.data_ptr(), centers.data_ptr(), *out.shape, x.shape[1])
    return out


def _em_distances(fn, x):
    centers, p = fn.x_ind_, fn.p_
    if _small(x, centers, p) or not torch.isfinite(x).all() or not torch.isfinite(centers).all():
        return torch.cdist(x, centers, p)
    spread = _margin(x.size(1))

    # A full-width draw can contain tens of billions of scalar powers.
    # Keep a screened FP32 estimate only in the low-mass tail of large
    # mixtures. Refine even the upper bounds within one 24-bit precision
    # unit of aggregate unnormalized mass relative to the leading term.
    large = len(x) * centers.numel() >= 32_000_000
    gap = max(24.0, math.log(len(centers)) + 24 * math.log(2.0)) if large else 128.0

    def candidates(points):
        distance = _distance(points, centers, p)
        ratio = distance / fn.stds_
        lower = fn.consts - (ratio * (1 + spread)) ** fn.q_
        upper = fn.consts - (ratio * (1 - spread)) ** fn.q_
        keep = (upper >= lower.amax(1, keepdim=True) - gap) | ~torch.isfinite(lower)
        return distance, keep

    # Avoid a redundant sweep on graphs with dense assignment probabilities.
    _, sample = candidates(x[:32])
    if sample.sum() * 4 > sample.numel():
        boxed = _box_distances(x, centers, p)
        if boxed is not None:
            return boxed
        return _dense_em(x, centers, p)
    # Also bound the temporary matrices for particularly large internal layers.
    tile = max(1, (1 << 20) // len(centers))
    out = x.new_empty((len(x), len(centers)))
    for i in range(0, len(x), tile):
        part = x[i : i + tile]
        d, keep = candidates(part)
        out[i : i + tile] = _refine(part, centers, p, keep, dist=d if large else None)
    return out


def evaluate_em(fn, x):
    d = _em_distances(fn, x)
    score = fn.consts - (d / fn.stds_).clamp_min(0) ** fn.q_
    return fn.out_func_(torch.softmax(score, dim=-1))
