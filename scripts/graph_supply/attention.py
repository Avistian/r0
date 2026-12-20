"""Isolate A100 attention kernels at the paper model's actual head dimensions."""

import time

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

SHAPES = {
    # Columns or rows, query length, key length and head width. All use eight heads.
    "summarize": (128, 128, 3072, 16),
    "broadcast": (128, 4096, 128, 16),
    "row": (1024, 516, 516, 16),
    "pool": (1024, 4, 516, 16),
    "context": (1, 25000, 18750, 64),
}


def inputs(shape, rng, *, device, dtype):
    size, q, k, d = shape

    def tensor(n):
        return (
            torch.randn((size, n, 8, d), device=device, generator=rng, dtype=dtype)
            .transpose(1, 2)
            .requires_grad_()
        )

    return tensor(q), tensor(k), tensor(k), tensor(q).detach()


def step(data):
    q, k, v, upstream = data
    out = F.scaled_dot_product_attention(q, k, v)
    return out.detach(), *torch.autograd.grad(out, (q, k, v), upstream)


def relative(reference, other):
    """Report errors, including the backward pass, against the same BF16 inputs."""
    return [
        float(
            torch.linalg.vector_norm(a.float() - b.float())
            / torch.linalg.vector_norm(a.float()).clamp_min(1e-12)
        )
        for a, b in zip(reference, other, strict=True)
    ]


def _sample(data, kernel, count):
    with sdpa_kernel(kernel):
        result = step(data)
        step(data)
        torch.cuda.synchronize()
        start = time.monotonic()
        for _ in range(count):
            step(data)
        torch.cuda.synchronize()
        return result, (time.monotonic() - start) / count


def profile(device, emit):
    rng = torch.Generator(device=device).manual_seed(7164)
    for name, shape in SHAPES.items():
        data = inputs(shape, rng, device=device, dtype=torch.bfloat16)
        reference = None
        for kernel in (
            SDPBackend.FLASH_ATTENTION,
            SDPBackend.CUDNN_ATTENTION,
            SDPBackend.EFFICIENT_ATTENTION,
        ):
            row = dict(section="attention", case=name, shape=shape, kernel=kernel.name, count=8)
            try:
                result, seconds = _sample(data, kernel, row["count"])
                if reference is None:
                    if kernel != SDPBackend.FLASH_ATTENTION:
                        raise ValueError("the reference FlashAttention kernel was unavailable")
                    reference = result
                errors = relative(reference, result)
                emit(dict(**row, status="complete", seconds=seconds, relative=errors))
                print(
                    f"stage=attention case={name} kernel={kernel.name} "
                    f"ms={seconds * 1e3:.3f} max_relative={max(errors):.5f}",
                    flush=True,
                )
                del result
            except RuntimeError as exc:
                emit(dict(**row, status="refused", reason=str(exc)[:500]))
                print(
                    f"stage=attention case={name} kernel={kernel.name} refused={str(exc)[:160]}",
                    flush=True,
                )
        del data, reference
        torch.cuda.empty_cache()
