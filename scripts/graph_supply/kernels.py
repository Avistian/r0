"""CPU evaluation kernels for sampled, immutable graph parameters."""

import torch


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


_SIMD = None
_CHOOSE = None


def enable_simd():
    """Compile before forking. Link without fast-math to preserve process FP settings."""
    import ctypes as c
    import subprocess
    from pathlib import Path
    from tempfile import TemporaryDirectory

    global _SIMD, _CHOOSE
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


def _refine(x, centers, p, keep):
    """Evaluate the exact distance only for candidate pairs, preserving tie order."""
    if keep.sum() * 4 > keep.numel():
        return torch.cdist(x, centers, p)
    dist = x.new_full(keep.shape, torch.inf)
    rows, cols = torch.where(keep)
    tile = max(1, (1 << 20) // x.size(1))
    for j in range(0, len(rows), tile):
        r, c = rows[j : j + tile], cols[j : j + tile]
        dist[r, c] = torch.cdist(x[r, None], centers[c, None], p).flatten()
    return dist


def nearest(x, centers, p):
    _validate(x, centers, p)
    if p in (1, 2) or len(centers) < 2 or len(x) * centers.numel() < 12_000:
        return torch.cdist(x, centers, p).argmin(-1)
    if not torch.isfinite(x).all() or not torch.isfinite(centers).all():
        return torch.cdist(x, centers, p).argmin(-1)
    m, width = x.shape
    a = (x.T if width <= 16 else x).contiguous()
    b = centers.contiguous()
    indices = torch.empty(m, dtype=torch.int64)
    uncertain = _CHOOSE(
        indices.data_ptr(), a.data_ptr(), b.data_ptr(), m, len(b), width, p, _margin(width)
    )
    if uncertain:
        rows = indices < 0
        points = x[rows]
        if uncertain * centers.numel() < 8_000_000:
            indices[rows] = torch.cdist(points, b, p).argmin(-1)
        else:
            d = _distance(points, b, p)
            radius = d.amin(1, keepdim=True) * (1 + _margin(width))
            keep = (d <= radius.clamp_min(1.0e-10)) | ~torch.isfinite(radius)
            indices[rows] = _refine(points, b, p, keep).argmin(-1)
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


def _em_distances(fn, x):
    centers, p = fn.x_ind_, fn.p_
    if _small(x, centers, p) or not torch.isfinite(x).all() or not torch.isfinite(centers).all():
        return torch.cdist(x, centers, p)
    spread = _margin(x.size(1))

    def candidates(points):
        ratio = _distance(points, centers, p) / fn.stds_
        lower = fn.consts - (ratio * (1 + spread)) ** fn.q_
        upper = fn.consts - (ratio * (1 - spread)) ** fn.q_
        return (upper >= lower.amax(1, keepdim=True) - 128) | ~torch.isfinite(lower)

    # Avoid a redundant sweep on graphs with dense assignment probabilities.
    sample = candidates(x[:32])
    if sample.sum() * 4 > sample.numel():
        boxed = _box_distances(x, centers, p)
        if boxed is not None:
            return boxed
        return torch.cdist(x, centers, p)
    # Beyond 128 log units the FP32 softmax contribution rounds to zero.
    # Re-evaluate every possible nonzero contributor with the original operation.
    return _refine(x, centers, p, candidates(x))


def evaluate_em(fn, x):
    d = _em_distances(fn, x)
    score = fn.consts - (d / fn.stds_).clamp_min(0) ** fn.q_
    return fn.out_func_(torch.softmax(score, dim=-1))
