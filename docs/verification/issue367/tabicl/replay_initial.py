"""Independently regenerate both starting fingerprints without any training evidence."""

import ctypes
import hashlib
import platform
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
from mixture367 import modal_reference, tabicl_train
from scale_learning import INITIAL

AVX_SHA = "e713d6fc64a0e034b13f2cf4b3b9d481fcb4ab0ea2a925154ee1286fe526d07a"


def build(work):
    if platform.machine() != "aarch64" or torch.__version__ != "2.15.0+cpu":
        raise RuntimeError("reproduction uses the original AArch64 verification environment")
    include = Path(torch.__file__).parent / "include"
    header = include / "ATen/native/cpu/avx_mathfun.h"
    if hashlib.sha256(header.read_bytes()).hexdigest() != AVX_SHA:
        raise ValueError("unexpected FP32 transcendental implementation")
    library = work / "box_muller.so"
    subprocess.run(
        [
            "g++",
            "-O3",
            "-fPIC",
            "-ffp-contract=fast",
            "-fno-strict-aliasing",
            "-fwrapv",
            "-I",
            str(include),
            "-shared",
            "-o",
            str(library),
            str(Path(__file__).with_suffix(".cpp")),
        ],
        check=True,
    )
    transform = ctypes.CDLL(str(library)).normal
    transform.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    transform.restype = ctypes.c_int
    return transform


def generate(transform, spec):
    def normal(*args, **kwargs):
        # Contiguous multiples of sixteen take exactly one uniform per scalar.
        x = torch.rand(*args, **kwargs)
        if (
            x.dtype != torch.float32
            or not x.is_contiguous()
            or x.device.type != "cpu"
            or transform(x.data_ptr(), x.numel()) != 0
        ):
            raise ValueError("unexpected initialization tensor")
        return x

    def digest():
        return tabicl_train.model.weight_fingerprint(tabicl_train.build(spec, "cpu"))

    local = digest()
    with patch.object(torch, "randn", normal):
        return local, digest()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        transform = build(Path(work))
        for letter in ("a", "b"):
            spec = modal_reference.spec(f"v2-typed-{letter}")
            initial = generate(transform, spec)
            print(spec["seed"], *initial, flush=True)
            if initial != INITIAL[spec["seed"]]:
                raise ValueError("unexpected initial weights")
